
import json
import re


INVALID_NUMBER_PATTERN = re.compile(r'[-+]?\d*\.?\#(?:IND|INF)', re.IGNORECASE)


def sanitize_json_string(raw: str) -> str:
    cleaned = INVALID_NUMBER_PATTERN.sub('0', raw)
    cleaned = re.sub(r'(?i)\bNaN\b', '0', cleaned)
    cleaned = re.sub(r'(?i)\bInfinity\b', '0', cleaned)
    return cleaned


def load_json_with_cleanup(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raw = sanitize_json_string(raw)
        data = json.loads(raw)

    dp = data.get('arm', {}).get('dp', {})
    if isinstance(dp, str):
        try:
            data['arm']['dp'] = json.loads(dp)
        except json.JSONDecodeError:
            cleaned_dp = sanitize_json_string(dp)
            data['arm']['dp'] = json.loads(cleaned_dp)[list(json.loads(cleaned_dp).keys())[0]]

    return data
