
import re
import unicodedata

import pandas as pd


def clean_text(text: str) -> str:
    """
    Normalize text without changing its meaning.

    Preserves:
    - Negation words
    - Numbers and dates
    - Punctuation
    - Capitalization
    - Multilingual characters
    """

    if not isinstance(text, str):
        raise ValueError("Claim must be a string")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Replace repeated whitespace with one space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    if not text:
        raise ValueError("Claim cannot be empty")

    return text


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean all claims while preserving original text
    and dataset metadata.
    """

    if "claim" not in df.columns:
        raise ValueError("Missing required column: claim")

    cleaned_df = df.copy()

    # Preserve original claims
    cleaned_df["raw_claim"] = cleaned_df["claim"]

    # Generate cleaned claims
    cleaned_df["clean_claim"] = (
        cleaned_df["claim"].apply(clean_text)
    )

    # Calculate text statistics
    cleaned_df["char_count"] = (
        cleaned_df["clean_claim"].str.len()
    )

    cleaned_df["word_count"] = (
        cleaned_df["clean_claim"].str.split().str.len()
    )

    # Identify modified claims
    cleaned_df["text_changed"] = (
        cleaned_df["raw_claim"]
        != cleaned_df["clean_claim"]
    )

    return cleaned_df


def main():

    examples = [
        "  India   won the match.  ",
        "He did NOT increase taxes.",
        "The price is   ₹500.",
        "The event happened in 2025.",
        "SATYAMLENS   detects misinformation.",
    ]

    print("=" * 50)
    print("SATYAMLENS - Text Cleaner")
    print("=" * 50)

    for example in examples:

        print(f"\nBefore: {repr(example)}")
        print(f"After:  {repr(clean_text(example))}")

    print("\nText cleaning demonstration passed!")


if __name__ == "__main__":
    main()
