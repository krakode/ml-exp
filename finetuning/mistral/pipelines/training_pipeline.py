import os
from google.cloud import aiplatform
from google_cloud_pipeline_components.v1.custom_job import (
    create_custom_training_job_op_from_component,
)
from kfp import compiler, dsl

# Configuration - can be overridden via environment variables
TRAIN_GPU = aiplatform.gapic.AcceleratorType.NVIDIA_TESLA_T4
TRAIN_GPU_COUNT = 1
MACHINE_TYPE = "n1-standard-8"
CONTAINER_IMAGE = os.getenv("CONTAINER_IMAGE", "your-registry/mistral-training:latest")


@dsl.container_component
def extract(
    training_set: dsl.Output[dsl.Dataset],
) -> dsl.ContainerSpec:
    return dsl.ContainerSpec(
        image=CONTAINER_IMAGE,
        command=["python3", "extract.py"],
        args=[
            "--training_set",
            training_set.path,
        ],
    )


@dsl.container_component
def train(
    training_set: dsl.Input[dsl.Dataset],
    hf_secret_id: str,
    overrides_json: str,
    artifact_dir: dsl.Output[dsl.Model],
    checkpoint_dir: dsl.Output[dsl.Artifact],
) -> dsl.ContainerSpec:
    return dsl.ContainerSpec(
        image=CONTAINER_IMAGE,
        command=["python3", "train.py"],
        args=[
            "--training_set",
            training_set.path,
            "--hf_secret_id",
            hf_secret_id,
            "--overrides_json",
            overrides_json,
            "--artifact_dir",
            artifact_dir.path,
            "--checkpoint_dir",
            checkpoint_dir.path,
        ],
    )


@dsl.pipeline(
    name="mistral-7b-lora-training",
    description="Mistral 7B LoRA fine-tuning pipeline",
)
def pipeline(
    project: str,
    location: str,
    service_account: str,
    base_output_directory: str,
    hf_secret_id: str = "huggingface-token",
    tensorboard_name: str = None,
    # Optional pipeline knobs; leave them as None to use dataclass defaults
    overrides_json: str = "{}",
):
    train_custom = create_custom_training_job_op_from_component(
        train,
        display_name="mistral-train",
        accelerator_type=TRAIN_GPU.name,
        accelerator_count=TRAIN_GPU_COUNT,
        machine_type=MACHINE_TYPE,
    )

    extract_task = extract()

    train_task = train_custom(
        project=project,
        location=location,
        service_account=service_account,
        base_output_directory=base_output_directory,
        display_name="mistral-train",
        tensorboard=tensorboard_name,
        training_set=extract_task.outputs["training_set"],
        hf_secret_id=hf_secret_id,
        overrides_json=overrides_json,
    )


if __name__ == "__main__":
    import os
    os.makedirs(".artefacts", exist_ok=True)
    compiler.Compiler().compile(pipeline, ".artefacts/pipeline.yaml")
