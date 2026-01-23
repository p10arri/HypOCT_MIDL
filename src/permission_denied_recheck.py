from pathlib import Path
import pandas as pd
import os
import pydicom as dicom

DATA_ROOT = Path("/optima/data")
CSV_PATH = Path("OPTIMA/processed/nineclasses/permission_denied.csv")
OUTPUT_CSV = Path("OPTIMA/processed/nineclasses/permission_denied_folder.csv")

IGNORED_FOLDERS = {'.Trash-1000', 'test_christina'} #set()


def resolve_by_fileset_id(fileset_id: str):
    """
    Try to locate bscan.dcm for a FileSetId.
    Returns:
      (path, denied_folder) where denied_folder is set if NO EXEC permission occurs
    """
    matches = []
    denied_folder = None

    for dataset_root in DATA_ROOT.iterdir():
        if not dataset_root.is_dir() or dataset_root.name in IGNORED_FOLDERS:
            continue

        candidate = dataset_root / fileset_id / "bscan.dcm"

        try:
            if candidate.exists():
                matches.append(candidate)
        except PermissionError:
            denied_folder = dataset_root.name
            print(f"[NO EXEC PERMISSION] {dataset_root / fileset_id}")
            return None, denied_folder

    if not matches:
        return None, None

    return matches[0], None


def visualize_5_files():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    print(f"\nLoaded {len(df)} denied entries\n")

    # Visualize 5 rows spaced 100 rows between them
    sample_df = df.iloc[::100].head(5)

    print(f"Testing {len(sample_df)} sampled entries\n")

    for i, row in sample_df.iterrows():
        fileset_id = row["FileSetId"]
        study = row["Study"]

        print("=" * 80)
        print(f"[{i}] Study={study} | FileSetId={fileset_id}")

        path, denied_folder = resolve_by_fileset_id(fileset_id)

        if path is None:
            print("RESULT: ❌ NOT FOUND anywhere under DATA_ROOT")
            continue

        print(f"FOUND PATH: {path}")

        # Permission checks
        print("Permission checks:")
        print(f"  exists(): {path.exists()}")
        print(f"  os.access(R_OK): {os.access(path, os.R_OK)}")
        print(f"  os.access(X_OK parent): {os.access(path.parent, os.X_OK)}")

        # Try opening the file
        try:
            dcm = dicom.dcmread(path, stop_before_pixels=True)
            print("DICOM READ: ✅ SUCCESS (header readable)")
        except PermissionError as e:
            print("DICOM READ: ❌ PERMISSION ERROR")
            print(f"  {e}")
        except Exception as e:
            print("DICOM READ: ❌ OTHER ERROR")
            print(f"  {type(e).__name__}: {e}")

    print("\nDone.")

def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"\nLoaded {len(df)} denied entries\n")

    output_rows = []

    for i, row in df.iterrows():
        fileset_id = row["FileSetId"]
        study = row["Study"]

        print("=" * 80)
        print(f"[{i}] Study={study} | FileSetId={fileset_id}")

        path, denied_folder = resolve_by_fileset_id(fileset_id)

        row_out = row.copy()
        row_out["DatasetFolder"] = denied_folder

        if denied_folder:
            reason = "PermissionDenied"
            print(f"RESULT: ❌ NO EXEC PERMISSION in folder '{denied_folder}'")

        elif path is None:
            reason = "NotFound"
            print("RESULT: ❌ NOT FOUND anywhere under DATA_ROOT")

        else:
            reason = "OK"
            print(f"FOUND PATH: {path}")

            try:
                dicom.dcmread(path, stop_before_pixels=True)
                print("DICOM READ: ✅ SUCCESS")
            except PermissionError:
                reason = "PermissionDenied"
                print("DICOM READ: ❌ PERMISSION ERROR")
            except Exception as e:
                reason = "NotFound"
                print(f"DICOM READ: ❌ ERROR ({type(e).__name__})")

        row_out["Reason"] = reason
        output_rows.append(row_out)

    out_df = pd.DataFrame(output_rows)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved permission-denied folder report to:\n  {OUTPUT_CSV}")

if __name__ == "__main__":
    visualize_5_files()
    #main()
