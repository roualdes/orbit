"""Summarize a TIDE run stored in S3 (run by orbit-analysis.yaml).

Downloads every <prefix>/<index>/*_metrics.json from the bucket, runs
experiments/overview.py on them (all replications, then --converged), and
uploads the tables to <prefix>/summary.md. With --jobs (the run's jobs.json)
it also lists the job indices that have no metrics yet: unfinished, still
running, or failed.

Credentials come from AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY (boto3's
usual variables); the endpoint and bucket from TIDE_ENDPOINT and TIDE_BUCKET.

Usage:
  python3 experiments/analyze_s3.py --prefix orbit/<run> [--jobs jobs.json]
      [--work-dir DIR] [--no-upload] [--baseline LABEL] [--rhat-cut 1.05]

Error metrics for models run without a reference come from the reference/
files baked into the analysis image (see overview.py), so rebuild it after
adding references.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import boto3

HERE = os.path.dirname(os.path.abspath(__file__))


def download_metrics(client, bucket, prefix, work_dir):
    """Download <prefix>/<index>/*_metrics.json; return the indices found."""
    indices = set()
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(prefix) + 1:]
            parts = rel.split("/")
            if len(parts) != 2 or not parts[1].endswith("_metrics.json"):
                continue
            dest = os.path.join(work_dir, *parts)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            client.download_file(bucket, key, dest)
            if parts[0].isdigit():
                indices.add(int(parts[0]))
    return indices


def overview(work_dir, args, converged):
    cmd = [sys.executable, os.path.join(HERE, "overview.py"), work_dir,
           "--markdown", "--rhat-cut", str(args.rhat_cut)]
    if args.baseline:
        cmd += ["--baseline", args.baseline]
    if converged:
        cmd.append("--converged")
    return subprocess.run(cmd, check=True, capture_output=True,
                          text=True).stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", default=os.environ.get("S3_PREFIX"),
                    help="the run's s3-prefix (default: $S3_PREFIX)")
    ap.add_argument("--bucket", default=os.environ.get("TIDE_BUCKET"))
    ap.add_argument("--endpoint", default=os.environ.get("TIDE_ENDPOINT"))
    ap.add_argument("--jobs", help="the run's jobs.json, to list missing jobs")
    ap.add_argument("--work-dir", help="keep the downloaded metrics here")
    ap.add_argument("--no-upload", action="store_true",
                    help="print the summary only")
    ap.add_argument("--baseline", default=None,
                    help="default: overview.py's (stan-w1000, else stan-default)")
    ap.add_argument("--rhat-cut", type=float, default=1.05)
    args = ap.parse_args()
    for name in ("prefix", "bucket", "endpoint"):
        if not getattr(args, name):
            ap.error(f"--{name} is required (or set its environment variable)")
    prefix = args.prefix.strip("/")

    client = boto3.client("s3", endpoint_url=args.endpoint)
    work_dir = args.work_dir or tempfile.mkdtemp(prefix="orbit-analysis-")
    found = download_metrics(client, args.bucket, prefix, work_dir)
    if not found:
        raise SystemExit(f"no metrics under s3://{args.bucket}/{prefix}/")

    lines = [f"# {prefix}", "",
             f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by "
             "`experiments/analyze_s3.py` from "
             f"s3://{args.bucket}/{prefix}/ ({len(found)} jobs with metrics).",
             f"Stuck = replications with max R-hat > {args.rhat_cut}.", ""]
    if args.jobs:
        with open(args.jobs) as f:
            n_jobs = len(json.load(f))
        missing = sorted(set(range(n_jobs)) - found)
        extra = sorted(found - set(range(n_jobs)))
        lines += [f"Jobs in jobs.json: {n_jobs}; without metrics: "
                  + (", ".join(map(str, missing)) if missing else "none"), ""]
        if extra:
            # Objects left by a different jobs.json under the same prefix.
            lines += ["Indices beyond jobs.json (another config under this "
                      "prefix?): " + ", ".join(map(str, extra)), ""]
    lines += ["## All replications", "", overview(work_dir, args, False),
              "## Converged replications only", "",
              overview(work_dir, args, True)]
    summary = "\n".join(lines)
    print(summary)

    if not args.no_upload:
        key = f"{prefix}/summary.md"
        client.put_object(Bucket=args.bucket, Key=key,
                          Body=summary.encode(), ContentType="text/markdown")
        print(f"uploaded s3://{args.bucket}/{key}")


if __name__ == "__main__":
    main()
