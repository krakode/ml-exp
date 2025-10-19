import argparse

import google.cloud.aiplatform as aip

parser = argparse.ArgumentParser()
parser.add_argument("-n", "--display-name", type=str)
parser.add_argument("-b", "--gcs-bucket", type=str)
parser.add_argument("-p", "--project", type=str)
parser.add_argument("-l", "--location", type=str)
parser.add_argument("-a", "--service-account", type=str)
parser.add_argument("-w", "--network", type=str, required=False)
parser.add_argument("-r", "--reserved-ip-ranges", nargs="+", type=str, required=False)

args = parser.parse_args()

project = args.project
location = args.location
service_account = args.service_account
pipeline_root = f"gs://{args.gcs_bucket}/kfp/{args.display_name}"

aip.init(
    project=project,
    location=location,
)

# Prepare the pipeline job
job = aip.PipelineJob(
    display_name=args.display_name,
    template_path=".artefacts/pipeline.yaml",
    pipeline_root=pipeline_root,
    enable_caching=False,
    parameter_values={
        "project": project,
        "location": location,
        "service_account": service_account,
        "base_output_directory": pipeline_root,
    },
)

submit_kwargs = {
    "service_account": args.service_account,
}

# Add network configuration if provided
if args.network:
    submit_kwargs["network"] = args.network

# Add reserved IP ranges if provided (for private networks)
reserved_ip_ranges = getattr(args, 'reserved_ip_ranges', None)
if reserved_ip_ranges:
    submit_kwargs["reserved_ip_ranges"] = reserved_ip_ranges

job.submit(**submit_kwargs)
