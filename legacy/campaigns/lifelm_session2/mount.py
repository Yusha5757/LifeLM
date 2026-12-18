"""Notebook-side verification for the additional Session 2 code and immutable parents."""

def stage_session2(project, payload_text, payload_sha, release_receipt_text, release_receipt_sha,
                   prior_receipt_sha, manifest_sha, base_sha, expected_count):
    prior_raw=(project/"bundle_receipt.json").read_bytes()
    require(hashlib.sha256(prior_raw).hexdigest()==prior_receipt_sha,"Verified V2.1 receipt differs")
    old=json_without_duplicates(prior_raw)
    raw=base64.b64decode(release_receipt_text,validate=True)
    expected=authenticated_receipt(raw,release_receipt_sha,manifest_sha,base_sha,expected_count)
    require(old.keys() <= expected.keys(),"Session 2 cannot remove previous members")
    changes={name for name,value in expected.items() if old.get(name)!=value}
    require(all(name=="lifelm_campaign_v2/campaign.py" or name.startswith("lifelm_session2/") for name in changes),
            "Session 2 attempted to modify a protected member")
    payload=base64.b64decode(payload_text,validate=True)
    require(hashlib.sha256(payload).hexdigest()==payload_sha,"Session 2 embedded update SHA-256 mismatch")
    additions=json_without_duplicates(gzip.decompress(payload))
    require(additions.keys()==changes,"Session 2 embedded update inventory mismatch")
    decoded={name:base64.b64decode(value,validate=True) for name,value in additions.items()}
    require(all(hashlib.sha256(value).hexdigest()==expected[name] for name,value in decoded.items()),
            "Session 2 embedded member SHA-256 mismatch")
    for name,value in decoded.items():
        output=project/name
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_bytes(value)
    (project/"bundle_receipt.json").write_bytes(raw)
    for name,digest in expected.items():
        require(sha256(mounted_payload(project,name))==digest,f"Session 2 staged member SHA-256 mismatch: {name}")
    require(sha256(project/"bundle_receipt.json")==release_receipt_sha,"Invalid runtime bundle receipt")
    return {"session":2,"runtime_receipt_sha256":release_receipt_sha,"embedded_update_sha256":payload_sha,
            "runtime_members":len(expected)}

def locate_parent(input_root,pinned_report_sha):
    root=input_root.resolve(strict=True)
    matches=[]
    for report in root.rglob("session_report.json"):
        if report.resolve()==report and report.is_relative_to(root) and sha256(report)==pinned_report_sha:
            matches.append(report.parent)
    require(len(matches)==1,"Attach exactly one copy of the prior fine-tune-v2-1-11hr committed notebook output")
    return matches[0]
