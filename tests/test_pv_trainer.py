# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Exercise the public PV training path with a synthetic one-layer FSDP student."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, LlamaConfig

import finetune
from src.glvq import GLVQLinear
from src.modelutils import save_quantized_model


def cli(tmp_path):
    return [
        "--base_model", str(tmp_path / "base"), "--quantized_model", str(tmp_path / "ptq"),
        "--dataset_name", str(tmp_path / "tokens"), "--block_type", "LlamaDecoderLayer",
        "--save", str(tmp_path / "pv"), "--update_codes", "--update_codebooks_and_scales",
        "--update_non_quantized_parameters", "--lr", "1e-4", "--code_lr", "1e-2",
        "--max_optimizer_steps", "2", "--save_every_steps", "1", "--gradient_checkpointing",
    ]


def _run_pv(rank, world_size, tmp_path, after_e2e):
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(),
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=45))
    try:
        _exercise_trainer(tmp_path, after_e2e)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("world_size, after_e2e", [(1, False), (1, True), (2, False)])
def test_pv_handoff_resume_and_export(tmp_path, world_size, after_e2e):
    if world_size == 1:
        _run_pv(0, 1, tmp_path, after_e2e)
    else:
        torch.multiprocessing.spawn(_run_pv, args=(world_size, tmp_path, after_e2e), nprocs=world_size)


def _exercise_trainer(tmp_path, after_e2e):
    torch.manual_seed(42)
    teacher = AutoModelForCausalLM.from_config(LlamaConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
        max_position_embeddings=64, use_cache=False,
    )).eval()
    ptq = copy.deepcopy(teacher)
    attention = ptq.model.layers[0].self_attn
    attention.q_proj = GLVQLinear.from_linear(attention.q_proj)
    attention.o_proj = GLVQLinear.from_linear(attention.o_proj)
    if not dist.get_rank():
        teacher.save_pretrained(tmp_path / "base")
        save_quantized_model(ptq, str(tmp_path / "ptq"))
    dist.barrier()
    command = cli(tmp_path)
    if after_e2e:
        with torch.no_grad():
            ptq.lm_head.weight.add_(0.0123456)
            attention.q_proj.quantized_weight.generators.mul_(1.001)
        path = tmp_path / "e2e.pt"
        torch.save(ptq.state_dict(), path)
        command += ["--initial_state_dict", str(path), "--p_optimizer", "adam"]
    args = finetune.parse_args(command)
    args.master_dtype = args.embed_dtype = args.load_dtype = torch.float32
    device = torch.device("cpu")

    def start():
        model, masters = finetune.load_student_model(args, device)
        optimizer = finetune.create_pv_optimizer(args, model, masters)
        assert [g["lamb"] for g in optimizer.param_groups] == [not after_e2e, not after_e2e, True]
        assert [g["lr"] for g in optimizer.param_groups] == [1e-4, 1e-4, 1e-2]
        assert optimizer.param_groups[-1]["betas"] == (0.0, 0.95)
        assert all(g["debias"] for g in optimizer.param_groups)
        return model, optimizer

    batch = {"input_ids": torch.arange(8)[None, :] + dist.get_rank()}

    gradients = []

    def step(model, optimizer):
        loss = finetune.compute_loss_on_batch(batch, teacher, model, amp_dtype=None, max_tokens_per_chunk=4)
        assert loss.isfinite()
        loss.backward()
        gradients.append({k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None})
        model.clip_grad_norm_(1.0)
        optimizer.step()
        finetune.clear_gradients(model, optimizer)
        return loss.detach()

    model, optimizer = start()
    finetune.trigger_fsdp_lazy_init_(lambda *_a, **_kw: batch, teacher, model, device, None)
    finetune.clear_gradients(model, optimizer)
    assert torch.equal(model.state_dict()["lm_head.weight"], ptq.lm_head.weight)
    name, master = next(optimizer.iterate_local_quantized_weights())
    prefix = name.removesuffix(".weight") + ".quantized_weight."
    assert torch.equal(master.generators, ptq.state_dict()[prefix + "generators"])
    step(model, optimizer)
    metadata = dict(total_optimizer_steps=1, grad_steps_accumulated=0, early_stop_on="wikitext2",
                    current_epoch=0, microbatches_since_epoch_start=4)
    assert not finetune.save_requested(args.save, device)
    if not dist.get_rank():
        Path(args.save + ".request").touch()
    assert finetune.save_requested(args.save, device)
    finetune.save_training_state(args, metadata, model, optimizer)
    assert metadata["pv_slot"] == 0

    resumed, restored = start()
    saved = {}
    finetune.load_training_state(args, saved, resumed, restored)
    finetune.trigger_fsdp_lazy_init_(lambda *_a, **_kw: batch, teacher, resumed, device, None)
    finetune.clear_gradients(resumed, restored)
    assert saved == metadata and not finetune.reached_budget(args, saved)
    for key, value in model.named_parameters():
        assert torch.equal(value, dict(resumed.named_parameters())[key]), ("before step", key)
    assert torch.equal(step(model, optimizer), step(resumed, restored))
    for key, value in gradients[-1].items():
        assert torch.equal(gradients[-2][key], value), ("gradient", key)
    state = dict(resumed.named_parameters())
    for key, value in model.named_parameters():
        assert torch.equal(value, state[key]), key
    saved.update(total_optimizer_steps=2, microbatches_since_epoch_start=8)
    finetune.save_training_state(args, saved, resumed, restored)
    assert saved["pv_slot"] == 1 and finetune.reached_budget(args, saved)
    finetune.save_model(args, resumed, restored, "final_model_state_dict.pt")
    state = torch.load(Path(args.save) / "final_model_state_dict.pt", weights_only=True)
    assert state.keys() == ptq.state_dict().keys()
    assert torch.equal(state[prefix + "codes"], master.codes)
    assert not torch.equal(state["lm_head.weight"], ptq.lm_head.weight)


def test_reject_wrong_endpoint_and_invalid_rates(tmp_path):
    model = torch.nn.Sequential(GLVQLinear.from_linear(torch.nn.Linear(128, 32)))
    path = tmp_path / "wrong.pt"
    state = model.state_dict()
    state["0.quantized_weight.codes"] = state["0.quantized_weight.codes"].bitwise_xor(1)
    torch.save(state, path)
    with pytest.raises(ValueError, match="E2E codes"):
        finetune.load_e2e_endpoint(model, path)
    with pytest.raises(SystemExit):
        finetune.parse_args(cli(tmp_path) + ["--code_lr", "nan"])
