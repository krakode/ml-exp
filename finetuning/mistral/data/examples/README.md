# Example Training Data

This directory contains toy datasets for testing and demonstration purposes.

## Files

- **`train.jsonl`**: A small example dataset for testing the fine-tuning pipeline
  - **Purpose**: Demonstration and testing only
  - **Size**: Minimal sample for quick pipeline validation
  - **Format**: JSONL (JSON Lines) with training examples
  - **Usage**: Replace with your actual training data for production use

## Using Your Own Data

To use your own training data:

1. **Replace the example file**: Copy your training data to this location
2. **Update the path**: Modify `extract.py` if you want to use a different filename
3. **Ensure format compatibility**: Make sure your data follows the expected JSON structure

## Data Format

The training data should be in JSONL format where each line contains a JSON object with your training examples.

**Important**: This is toy data only - replace with real training data for actual fine-tuning.