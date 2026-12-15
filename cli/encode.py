"""CLI subcommand for encoding raw formulation CSVs into numeric features."""

from ..data.dataset import Dataset


def add_encode_command(subparsers):
    """Register the ``encode`` subcommand with the argument parser.

    Adds arguments for per-component molecular encoding (Morgan FP, Mordred,
    LiON, count MFP, RDKit, Uni-Mol), dimensionality reduction, and output
    control.

    Args:
        subparsers: The ``argparse`` subparser group returned by
            ``ArgumentParser.add_subparsers()``.
    """
    parser = subparsers.add_parser(
        "encode",
        help="Encode raw formulation CSV into numeric features",
    )

    parser.add_argument("--input", required=True, help="Path to raw LNPDB-format CSV")
    parser.add_argument("--output", required=True, help="Path for encoded output CSV")

    # IL encoding options
    parser.add_argument(
        "--IL-n-pcs-morgan", type=int, default=0, help="Number of Morgan fingerprint PCs for IL (default: 0)"
    )
    parser.add_argument(
        "--IL-n-pcs-mordred", type=int, default=0, help="Number of Mordred descriptor PCs for IL (default: 0)"
    )
    parser.add_argument(
        "--IL-n-pcs-lion",
        type=int,
        default=0,
        help="Number of LiON encoding PCs for IL (default: 0). Cannot be combined with Morgan/Mordred for IL.",
    )

    # HL encoding options
    parser.add_argument(
        "--HL-n-pcs-morgan", type=int, default=0, help="Number of Morgan fingerprint PCs for HL (default: 0)"
    )
    parser.add_argument(
        "--HL-n-pcs-mordred", type=int, default=0, help="Number of Mordred descriptor PCs for HL (default: 0)"
    )

    # CHL encoding options
    parser.add_argument(
        "--CHL-n-pcs-morgan", type=int, default=0, help="Number of Morgan fingerprint PCs for CHL (default: 0)"
    )
    parser.add_argument(
        "--CHL-n-pcs-mordred", type=int, default=0, help="Number of Mordred descriptor PCs for CHL (default: 0)"
    )

    # PEG encoding options
    parser.add_argument(
        "--PEG-n-pcs-morgan", type=int, default=0, help="Number of Morgan fingerprint PCs for PEG (default: 0)"
    )
    parser.add_argument(
        "--PEG-n-pcs-mordred", type=int, default=0, help="Number of Mordred descriptor PCs for PEG (default: 0)"
    )

    # Reduction
    parser.add_argument(
        "--reduction",
        default="pls",
        choices=["pca", "pls", "none"],
        help="Dimensionality reduction: pca, pls (default), or none",
    )

    # Output control
    parser.add_argument(
        "--only-encodings", action="store_true", help="Output only the encoding lookup tables, not the full dataset"
    )

    parser.set_defaults(func=run_encode)


def run_encode(args):
    """Encode a raw LNPDB-format CSV into numeric features and write to disk.

    Reads the input CSV, validates encoding constraints (e.g. LiON cannot be
    combined with Morgan/Mordred for IL), builds the per-component encoding
    specification, and delegates to ``Dataset.encode_dataset``.

    Args:
        args: Parsed CLI arguments with attributes ``input``, ``output``,
            ``reduction``, ``only_encodings``, and per-component PC counts
            (e.g. ``IL_n_pcs_morgan``).

    Raises:
        ValueError: If LiON encoding is combined with Morgan or Mordred
            for IL.
    """
    dataset = Dataset.from_lnpdb_csv(args.input)

    # Validate IL encoding constraints upfront
    if args.IL_n_pcs_lion > 0 and (args.IL_n_pcs_morgan > 0 or args.IL_n_pcs_mordred > 0):
        raise ValueError(
            "LiON encoding cannot be combined with Morgan or Mordred for IL. "
            "Use either --IL-n-pcs-lion OR --IL-n-pcs-morgan/--IL-n-pcs-mordred."
        )

    enc = {
        "IL": {
            "mfp": args.IL_n_pcs_morgan,
            "mordred": args.IL_n_pcs_mordred,
            "lion": args.IL_n_pcs_lion,
        },
        "HL": {
            "mfp": args.HL_n_pcs_morgan,
            "mordred": args.HL_n_pcs_mordred,
        },
        "CHL": {
            "mfp": args.CHL_n_pcs_morgan,
            "mordred": args.CHL_n_pcs_mordred,
        },
        "PEG": {
            "mfp": args.PEG_n_pcs_morgan,
            "mordred": args.PEG_n_pcs_mordred,
        },
    }

    encoded = dataset.encode_dataset(
        enc,
        encoding_csv_path=args.output,
        only_encodings=args.only_encodings,
        reduction=args.reduction,
        allow_fit_on_all=True,  # single deployment frame, no held-out rows
    )

    print(f"Encoded dataset written to {args.output}")
    print(f"  Rows: {len(encoded.df)}")
    print(f"  Columns: {len(encoded.df.columns)}")
