# Security policy

## Supported versions

Only the latest commit on `main` gets fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub: on the [Security tab](https://github.com/WinterBlossom0/Phase-LoRA/security), choose "Report a vulnerability".

You will get an answer within 7 days. A confirmed problem is fixed on `main`, and the report is credited unless you ask otherwise.

## Note on weight files

The adapters on this repository's Hugging Face page (WinterBlossom/phase-lora) are safetensors files. The training scripts save PyTorch files (`.pt`); load those only from sources you trust.
