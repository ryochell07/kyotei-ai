"""秘密の値を伏せる。ログと、暗号化される DB に残す文面の両方に通す。"""
from __future__ import annotations

import os
import re

_SECRET_ENV = ("KYOTEI_STATE_KEY", "KYOTEI_SITE_PASSPHRASE", "GH_TOKEN", "GITHUB_TOKEN")
_BEARER = re.compile(r"(?i)\b(bearer)\s+\S+")
_CREDENTIAL = re.compile(r"(?i)\b(authorization|set-cookie|cookie|api[_-]?key|token|password|passphrase|secret)\s*[:=]\s*\S+")


def mask_text(text: str) -> str:
    for name in _SECRET_ENV:
        value = os.environ.get(name)
        if value:
            text = text.replace(value, "***")
    return _CREDENTIAL.sub(r"\1=***", _BEARER.sub(r"\1 ***", text))
