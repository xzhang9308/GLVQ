# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

import json
from pathlib import Path
import subprocess
import sys

import pytest

from run import ROOT, commands, exported_layers, load_config, training_complete
import run


def config_file(tmp_path, **changes):
    config = dict(
        profile="qwen25-7b", model="base", output="output", redpajama="rp", c4="c4.arrow", wiki="wiki.arrow"
    )
    config.update(changes)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_portable_dry_run_writes_nothing(tmp_path):
    path = config_file(tmp_path)
    result = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), str(path), "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[export-final]" in result.stdout
    assert "[pv-ppl]" in result.stdout
    assert "[extended-ppl]" not in result.stdout and "[p-only]" not in result.stdout
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("profile", ["mistral7b", "llama2-7b", "llama31-8b", "qwen25-7b"])
def test_fixed_recipe_and_final_checkpoint_handoff(tmp_path, profile):
    config = load_config(config_file(tmp_path, profile=profile, pipeline="ptq-e2e"))
    plan = dict(commands(config))
    ptq = plan["ptq"]
    assert ptq[ptq.index("--glvq_codebook") + 1] == "e8p"
    assert ptq[ptq.index("--glvq_dimension") + 1] == "8"
    for stage in ("p-only", "extended"):
        cmd = plan[stage]
        assert cmd[cmd.index("--lr") + 1] == "1e-5"
        assert cmd[cmd.index("--max_epochs") + 1] == "5"
        assert cmd[cmd.index("--max_optimizer_steps") + 1] == "1280"
        assert "--update_codes" not in cmd and "--offload_student_params" not in cmd
    assert "--update_non_quantized_parameters" not in plan["p-only"]
    assert "--update_non_quantized_parameters" in plan["extended"]
    for stage in ("export-p-only", "export-final"):
        cmd = plan[stage]
        assert cmd[cmd.index("--p_finetuned_state_dict") + 1].endswith("final_model_state_dict.pt")
    assert ("--use_fast_tokenizer" in plan["extended"]) == (profile == "qwen25-7b")


@pytest.mark.parametrize(
    "changes",
    [
        {"gpus": [0, 0]},
        {"gpus": [0, 1, 2]},
        {"loss_tokens_per_chunk": 0},
        {"accuracy": "false"},
        {"unknown": 1},
    ],
)
def test_invalid_config_fails_early(tmp_path, changes):
    with pytest.raises(ValueError):
        load_config(config_file(tmp_path, **changes))


def test_training_completion_requires_budget_and_final_weights(tmp_path):
    import torch

    torch.save({"total_optimizer_steps": 1280}, tmp_path / "metadata.pt")
    assert not training_complete(tmp_path, 1280)
    (tmp_path / "final_model_state_dict.pt").touch()
    assert training_complete(tmp_path, 1280)
    assert not training_complete(tmp_path, 2560)


def test_export_completeness_does_not_require_ptq_args(tmp_path):
    for name in ("0.pth", "1.pth", "not_quantized_weights.pt"):
        (tmp_path / name).touch()
    assert exported_layers(tmp_path, 2)
    assert not exported_layers(tmp_path, 3)


def prepare_inputs(tmp_path):
    (tmp_path / "base").mkdir()
    (tmp_path / "base/config.json").write_text(json.dumps({"model_type": "qwen2", "num_hidden_layers": 1}))
    (tmp_path / "rp").mkdir()
    (tmp_path / "c4.arrow").touch()
    (tmp_path / "wiki.arrow").touch()
    return config_file(tmp_path)


def test_pipeline_resume_and_config_mismatch(tmp_path, monkeypatch):
    config = prepare_inputs(tmp_path)
    checkpoint = tmp_path / "output/ptq/checkpoint"
    script = (
        f"from pathlib import Path; p=Path({str(checkpoint)!r}); p.mkdir(parents=True); "
        "[(p/n).touch() for n in ('0.pth','args.pt','not_quantized_weights.pt')]"
    )
    monkeypatch.setattr(run, "commands", lambda _: [("ptq", [sys.executable, "-c", script])])
    monkeypatch.setattr(sys, "argv", ["run.py", str(config)])
    run.main()
    assert json.loads((tmp_path / "output/status.json").read_text())["status"] == "complete"
    run.main()  # Re-running the subprocess would fail at mkdir, so success verifies skipping.
    assert len(list((tmp_path / "output/ptq").glob("run-*.log"))) == 1
    changed = json.loads(config.read_text())
    changed["loss_tokens_per_chunk"] = 2048
    config.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Inputs/settings/source changed"):
        run.main()


def test_failed_stage_is_not_marked_complete(tmp_path, monkeypatch):
    config = prepare_inputs(tmp_path)
    monkeypatch.setattr(run, "commands", lambda _: [("ptq", [sys.executable, "-c", "raise SystemExit(2)"])])
    monkeypatch.setattr(sys, "argv", ["run.py", str(config)])
    with pytest.raises(RuntimeError, match="failed"):
        run.main()
    assert not (tmp_path / "output/ptq/complete.json").exists()
    assert json.loads((tmp_path / "output/status.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("profile", run.PROFILES)
@pytest.mark.parametrize("pipeline", run.PIPELINES)
def test_pipeline_handoffs_and_cli(tmp_path, profile, pipeline):
    from finetune import parse_args

    config = load_config(config_file(tmp_path, profile=profile, pipeline=pipeline, accuracy=True))
    plan = dict(commands(config))
    direct = pipeline == "ptq-pv"
    assert ("--skip-e2e" in plan["prepare-data"]) == direct
    assert ("extended" in plan) == ("p-only" in plan) == (not direct)
    assert ("pv" in plan) == ("prepare-pv" in plan) == pipeline.endswith("-pv")
    args = {key: parse_args(cmd[cmd.index("finetune.py") + 1:])
            for key, cmd in plan.items() if key in ("p-only", "extended", "pv")}
    ptq = plan["ptq"]
    assert ptq[ptq.index("--finetune_max_epochs") + 1] == ("8" if direct else "2")
    if not direct:
        assert not args["p-only"].update_codes and not args["extended"].update_codes
        assert Path(args["extended"].quantized_model).name == "p-only-export"
    if "pv" not in plan:
        assert "--p_finetuned_state_dict" in plan["export-final"]
        return
    pv = args["pv"]
    assert pv.update_codes and pv.update_non_quantized_parameters and pv.update_codebooks_and_scales
    assert pv.batch_size * pv.model_seqlen == 2**20
    assert pv.save_every_steps == 128 and pv.max_epochs == 1
    assert pv.quantized_model == str(tmp_path / "output/ptq/checkpoint")
    assert pv.max_code_change_per_step == pv.code_trust_ratio == 0.01
    assert pv.dataset_name.endswith("/pv-hf")
    if direct:
        assert (pv.p_optimizer, pv.lr, pv.code_lr) == ("lamb", 1e-4, 1e-2)
        assert pv.initial_state_dict is None
    else:
        assert (pv.p_optimizer, pv.lr, pv.code_lr) == ("adam", 1e-6, 3e-3)
        assert pv.initial_state_dict == Path(args["extended"].save) / "final_model_state_dict.pt"
    final = plan["export-final"]
    assert final[final.index("--pv_finetuned_state_dict") + 1] == str(Path(pv.save) / "final_model_state_dict.pt")
    assert list(plan)[-3:] == ["export-final", "pv-ppl", "pv-accuracy"]
    assert plan["pv-ppl"][-1] == str(tmp_path / "output/model")


@pytest.mark.parametrize("direct", [True, False])
def test_import_checkpoint_skips_prior_training(tmp_path, direct):
    settings = {} if direct else dict(pipeline="ptq-e2e-pv", e2e_state="old/extended.pt")
    plan = dict(commands(load_config(config_file(tmp_path, **settings, ptq_checkpoint="old/ptq",
                                                pv_steps=7, pv_v_lr=0.006))))
    assert not {"ptq", "p-only", "extended", "float-ppl"} & plan.keys()
    assert "--eval-only" in plan["prepare-data"]
    assert str(tmp_path / "old/ptq") in plan["pv"]
    assert (str(tmp_path / "old/extended.pt") in plan["pv"]) == (not direct)
    assert plan["pv"][plan["pv"].index("--code_lr") + 1] == "0.006"
    assert plan["pv"][plan["pv"].index("--max_optimizer_steps") + 1] == "7"
    assert plan["prepare-pv"][-2:] == ["--steps", "7"]


@pytest.mark.parametrize("changes", [
    dict(pipeline="unknown"), dict(pipeline="ptq-e2e", pv_v_lr=0.1),
    dict(e2e_state="state"), dict(pipeline="ptq-e2e-pv", ptq_checkpoint="ptq"),
    dict(pv_steps=True), dict(pv_steps=0), dict(pv_v_lr=float("inf")), dict(pv_p_lr=-1),
])
def test_invalid_pv_options(tmp_path, changes):
    with pytest.raises(ValueError):
        load_config(config_file(tmp_path, **changes))
