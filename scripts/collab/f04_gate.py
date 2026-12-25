"""Refuse to run any F04 confirmation block until the researcher has approved the frozen protocol."""
import sys
from pathlib import Path
APPROVAL = Path(__file__).resolve().parents[2] / 'research/finalization/F03_FREEZE/FREEZE_APPROVAL_PENDING.md'


def require_approval():
    txt = APPROVAL.read_text(encoding='utf-8')
    if 'PENDING_RESEARCHER_APPROVAL' in txt:
        sys.exit('F04 is blocked: FREEZE_APPROVAL_PENDING.md still says PENDING_RESEARCHER_APPROVAL (no researcher approval recorded).')
