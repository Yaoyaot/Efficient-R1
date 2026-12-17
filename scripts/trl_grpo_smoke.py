"""Optional E3 loss baseline. Run only in the isolated TRL environment."""

from importlib.metadata import version
import os
from pathlib import Path


def make_baseline(policy, tokenizer, directory, config):
    from trl import GRPOConfig, GRPOTrainer

    if version("trl") != "0.19.0" or config["generation"]["temperature"] != 1.0:
        raise ValueError("E3 requires TRL 0.19.0 and temperature 1")
    train, gen, loss = config["train"], config["generation"], config["loss"]
    cpu = next(policy.parameters()).device.type == "cpu"

    class SharedScores(GRPOTrainer):
        # Keep the BF16 forward, FP32 log-softmax, causal shift and M1 reference identical.
        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
            return self.scores[:, -logits_to_keep:]

    def fixed_rewards(**kwargs):
        raise RuntimeError("E3 receives the project's R0 advantages")

    args = GRPOConfig(
        output_dir=str(directory / "trl"), use_cpu=cpu, report_to="none", bf16=not cpu,
        fp16=False, gradient_checkpointing=False, seed=train["seed"],
        per_device_train_batch_size=gen["group_size"], num_generations=gen["group_size"],
        num_iterations=train["policy_epochs"], max_prompt_length=gen["max_prompt_tokens"],
        max_completion_length=gen["max_new_tokens"], temperature=1., top_p=1., top_k=0,
        beta=loss["beta"], epsilon=loss["eps_low"], epsilon_high=loss["eps_high"],
        scale_rewards=False, loss_type="grpo")
    trainer = SharedScores(model=policy, args=args, processing_class=tokenizer, reward_funcs=fixed_rewards)
    policy.eval()

    def compute(rollout, rows, new, advantages):
        batch = rollout.batch
        ids = batch.input_ids[rows]
        width = ids.size(1) - int(batch.lengths.max())
        inputs = dict(prompt_ids=ids[:, :width], prompt_mask=batch.attention_mask[rows, :width].long(),
                      completion_ids=ids[:, width:], completion_mask=batch.action_mask[rows, width-1:].long(),
                      old_per_token_logps=rollout.old_logp[rows, width-1:],
                      ref_per_token_logps=rollout.ref_logp[rows, width-1:], advantages=advantages)
        trainer.scores = new
        try:
            return trainer.compute_loss(policy, inputs)
        finally:
            trainer.scores = None

    return compute


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      WANDB_MODE="disabled")
    from efficient_r1.trainers.online_loop import run_smoke
    from efficient_r1.utils.config import load_config

    config = load_config(Path("configs/grpo_smoke.yaml"), ["generation.temperature=1.0"])
    run_smoke(config, Path("artifacts/runs"), baseline_factory=make_baseline)
