"""F05: assemble FINAL_RESEARCH_PACKAGE/ from the repository (copies only; nothing is recomputed here).
Copyrighted articles are not included (bibliographic records only)."""
import hashlib, json, shutil
from pathlib import Path

ROOT = Path('.'); PK = ROOT / 'FINAL_RESEARCH_PACKAGE'
F = ROOT / 'research/finalization'
MAP = {
    '00_README_AND_RESEARCH_GUIDE': [],
    '01_RESEARCH_QUESTIONS': [F / 'F03_FREEZE/FINAL_RESEARCH_SCOPE.md', F / 'F03_FREEZE/HYPOTHESIS_SPECIFICATIONS.csv', F / 'F03_FREEZE/RESEARCHER_DECISIONS_TR.md',
                              F / 'F03_FREEZE/STUDENT_RESEARCH_PLAN_TR.md', 'research/RESEARCHER_MODEL_NOTES_2026-12-03.md'],
    '02_LITERATURE_AND_ORIGINALITY': [F / 'F02_REVIEW/SYSTEMATIC_LITERATURE_REVIEW.md', F / 'F02_REVIEW/LITERATURE_COMPARISON_MATRIX.csv', F / 'F02_REVIEW/ORIGINALITY_ASSESSMENT.md',
                                      F / 'F02_REVIEW/CONTRIBUTION_RECOMMENDATION.md', F / 'F02_REVIEW/REFERENCES.bib', F / 'F02_REVIEW/SOURCE_MANIFEST.json',
                                      F / 'F02_REVIEW/PERMITTED_SCIENTIFIC_CLAIMS.md', F / 'F02_REVIEW/F02_REVIEW_REPORT.md'],
    '03_MATHEMATICAL_MODEL': [F / 'F01_AUDIT/FINAL_MATHEMATICAL_MODEL.md'],
    '04_THEOREMS_PROOFS_COUNTEREXAMPLES': [F / 'F01_AUDIT/MATHEMATICAL_PROOF_AUDIT.md', F / 'F01_AUDIT/CLAIMS_LEDGER.csv'],
    '05_ALGORITHMS_AND_PSEUDOCODE': [F / 'F01_AUDIT/ALGORITHM_SPECIFICATIONS.md', F / 'F03_FREEZE/MODEL_AND_ALGORITHM_MANIFEST.json'],
    '06_DATA_AND_PARAMETER_PROVENANCE': [F / 'F02_REVIEW/PARAMETER_REGISTRY.csv', F / 'F02_REVIEW/DATA_PROVENANCE_REPORT.md', F / 'F03_FREEZE/DISTRICT_INDICATORS.csv',
                                         F / 'F02_REVIEW/OPERATIONAL_DATA_REQUEST_TR.md'],
    '07_EXPERIMENTS_E01_E05': ['research/collaboration/CONSOLIDATED_E01_E05.md'] + sorted(str(p) for p in ROOT.glob('results/collaboration/E0*/E0*_REPORT.md'))
                              + sorted(str(p) for p in ROOT.glob('results/collaboration/E0*/E0*_PREREGISTRATION*.json')),
    '08_FINAL_CONFIRMATION': [F / 'F03_FREEZE/CONFIRMATION_PROTOCOL_DRAFT.md', F / 'F03_FREEZE/FREEZE_APPROVAL_PENDING.md', F / 'F03_FREEZE/COMPUTATIONAL_BUDGET.md',
                              F / 'F03_FREEZE/POWER_FROM_EXPLORATORY.json', F / 'F04_PRECHECK/PRECHECK_REPORT.md', F / 'F04_CONFIRMATION/F04_REPORT.md',
                              F / 'F04_CONFIRMATION/F04_RESULTS.json', F / 'F04_CONFIRMATION/DEVIATIONS.md', F / 'F04_CONFIRMATION/POLICY_INFORMATION_COMPARISON.md'],
    '09_FIGURES_MAPS_TABLES': sorted(str(p) for p in (F / 'F04_CONFIRMATION').glob('*.csv')) + sorted(str(p) for p in (F / 'F04_CONFIRMATION/figures').glob('*.png'))
                              + sorted(str(p) for p in ROOT.glob('results/collaboration/E0*/tables/*.csv')) + sorted(str(p) for p in ROOT.glob('report/E0*_rapor*.html')),
    '10_SOURCE_CODE_AND_REPRODUCIBILITY': [F / 'F01_AUDIT/REPRODUCTION_COMMANDS.md', F / 'F01_AUDIT/INSTALLATION_TR.md', F / 'F01_AUDIT/requirements-cloud-f01.lock',
                                           F / 'F01_AUDIT/CORRECTNESS_TEST_REPORT.md'],
    '11_LIMITATIONS': [F / 'F01_AUDIT/BLOCKERS_AND_LIMITATIONS.md', F / 'F01_AUDIT/RESEARCH_INTEGRITY_RECORD.md', F / 'F02_REVIEW/RESEARCHER_CONTRIBUTION_RECORD.md',
                       F / 'F02_REVIEW/COMPETITION_RULES_AND_AI_ASSISTANCE.md', F / 'F03_FREEZE/COMPETITION_INQUIRY_TR.md', F / 'F05_PACKAGE/FINAL_LIMITATIONS.md'],
    '12_TURKISH_RESEARCHER_GUIDE': [],
}
CODE = ['src', 'scripts/collab', 'tests_final']

if __name__ == '__main__':
    if PK.exists():
        shutil.rmtree(PK)
    man = []
    for folder, files in MAP.items():
        d = PK / folder; d.mkdir(parents=True)
        for f in files:
            f = Path(f)
            if not f.exists():
                print('MISSING', f); continue
            shutil.copy2(f, d / f.name)
    for c in CODE:
        shutil.copytree(c, PK / '10_SOURCE_CODE_AND_REPRODUCIBILITY' / c.replace('/', '_'), ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for g in ('README.md', 'ARASTIRMA_REHBERI_TR.md', 'MATEMATIK_OKUMA_REHBERI_TR.md', 'YEREL_KURULUM_TR.md'):
        src = F / 'F05_PACKAGE' / g
        if src.exists():
            shutil.copy2(src, PK / ('00_README_AND_RESEARCH_GUIDE' if g == 'README.md' else '12_TURKISH_RESEARCHER_GUIDE') / g)
    shutil.copy2('research/collaboration/RESEARCH_LOG.md', PK / '00_README_AND_RESEARCH_GUIDE' / 'RESEARCH_LOG.md')
    for p in sorted(PK.rglob('*')):
        if p.is_file():
            man.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(PK)}")
    (PK / 'CHECKSUMS.sha256').write_text('\n'.join(man) + '\n')
    print(len(man), 'files')
