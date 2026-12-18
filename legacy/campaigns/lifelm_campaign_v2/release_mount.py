"""Notebook-side verification for the V2.1 update using the pinned V2 dataset."""

import base64
import gzip


def stage_release(input_root, project, releases, receipt_text, patch_text, patch_sha, explicit=None):
    # The standard, embedded stage_bundle verifier does the initial full verification.
    root = input_root.resolve(strict=True)
    if explicit is None:
        ordered = ("CORRECTED", "ORIGINAL")
        zips = {label: sorted(root.rglob(releases[label][0])) for label in ordered}
        if any(zips.values()):
            label = next(label for label in ordered if zips[label])
            paths = zips[label]
        else:
            mounts = {}
            for raw in sorted(root.rglob("bundle_receipt.json")):
                if raw.is_file() and raw.resolve() == raw and raw.is_relative_to(root):
                    mounts.setdefault(sha256(raw), []).append(raw.parent)
            label = next((label for label in ordered if releases[label][2] in mounts), None)
            require(label is not None, "No authenticated V2 or V2.1 extracted dataset receipt found")
            paths = mounts[releases[label][2]]
        require(len(paths) == 1, "Several matching datasets are attached. Attach one copy of the dataset.")
        source = paths[0]
    else:
        source = select_mount(root, "", explicit)
        label = next((label for label, pins in releases.items() if (
            sha256(source / "bundle_receipt.json") == pins[2] if source.is_dir() else source.name == pins[0]
        )), None)
        require(label is not None, "Explicit dataset is not a pinned V2 or V2.1 input")
    proof = stage_bundle(root, project, *releases[label], explicit=source)
    _, _, new_receipt, manifest, base, count = releases["CORRECTED"]
    expected_raw = base64.b64decode(receipt_text, validate=True)
    expected = authenticated_receipt(expected_raw, new_receipt, manifest, base, count)
    if label == "ORIGINAL":
        original_raw = (project / "bundle_receipt.json").read_bytes()
        original = json_without_duplicates(original_raw)
        require(original.keys() == expected.keys(), "V2 update cannot change the payload inventory")
        changed = {name for name, digest in expected.items() if original[name] != digest}
        payload = base64.b64decode(patch_text, validate=True)
        require(hashlib.sha256(payload).hexdigest() == patch_sha, "Embedded V2.1 update SHA-256 mismatch")
        replacements = json_without_duplicates(gzip.decompress(payload))
        require(replacements.keys() == changed and all(
            name.startswith("lifelm_campaign_v2/") and name.endswith(".py") for name in changed
        ), "Embedded V2.1 update differs from its reviewed code-only inventory")
        decoded = {name: base64.b64decode(value, validate=True) for name, value in replacements.items()}
        require(all(hashlib.sha256(value).hexdigest() == expected[name] for name, value in decoded.items()),
                "Updated code does not match the V2.1 receipt")
        for name, value in decoded.items():
            (project / name).write_bytes(value)
        (project / "bundle_receipt.json").write_bytes(expected_raw)
    for name, digest in expected.items():
        require(sha256(mounted_payload(project, name)) == digest, f"V2.1 payload SHA-256 mismatch: {name}")
    require(sha256(project / "bundle_receipt.json") == new_receipt, "V2.1 final receipt SHA-256 mismatch")
    return {**proof, "input_release": label, "runtime_release": "V2.1",
            "runtime_receipt_sha256": new_receipt, "applied_embedded_update": label == "ORIGINAL"}
