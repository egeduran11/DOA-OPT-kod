"""F02: references, literature comparison matrix and source manifest (single source of truth)."""
import csv, json
from pathlib import Path

OUT = Path('research/finalization/F02_REVIEW')
# access: FT = full text read (relevant sections), AB = abstract / publisher page read, MD = bibliographic metadata only
R = [
 # key, type, authors, year, title, venue, vol_pages, doi_or_url, access, verified_on, theme, relation, classes_touched, difference
 ('gomesdasilva2026', 'article', 'Gomes da Silva, C. and Fernandes, M. E. and others (author list per Crossref)', 2026, 'Sustainable Location of Reverse Vending Machines', 'Circular Economy and Sustainability', '6(2), art. 106', '10.1007/s43615-026-00825-2', 'MD', '2026-12-06',
  'RVM location', 'closest application paper: RVM location with spatial-interaction (Huff-type) demand; expansion/relocation listed as future work', 'application', 'no capacity-scarcity analysis, no nested/expansion regret, no slot-limited bundles reported in accessible metadata (full text not accessed)'),
 ('bedoya2024', 'incollection', 'Bedoya, S. and Mejia, J. L. and Maya-Duque, P. and Villegas, J. G.', 2024, 'A multiobjective maximal covering/p-dispersion model for reverse vending machine location', 'Evolution and Trends of Sustainable Approaches (Elsevier)', 'pp. 111-127', '10.1016/B978-0-443-21651-0.00015-2', 'MD', '2026-12-03',
  'RVM location', 'RVM location as MCLP + dispersion', 'application', 'coverage objective, no capacity/behaviour, static'),
 ('basaran2025', 'article', 'Basaran, H. and Yuksel, Z. and Mete, S.', 2025, 'A Two-Stage Approach for Location Selection and Routing of Reverse Vending Machines Using the Entropy-Based QUALIFLEX Method', 'Journal of Transportation and Logistics', '10(2):344-361', '10.26650/JTL.2025.1661814', 'AB', '2026-12-06',
  'RVM location (Turkey)', 'Turkish RVM location + routing, MCDM', 'application', 'MCDM ranking + CVRP; no optimisation under budget/behaviour uncertainty'),
 ('boonmee2025', 'article', 'Boonmee, C. and Khuankaew, N. and Mongkolkittaveepol, P.', 2025, 'Fuzzy multi-objective optimization for the placement of reverse vending machine in urban waste management system', 'BAREKENG: Journal of Mathematics and Its Applications', '19(4):3033-3046', '10.30598/barekengvol19no4pp3033-3046', 'AB', '2026-12-06',
  'RVM location', 'fuzzy multi-objective RVM placement, Lampang (17 candidates)', 'application', 'small static instance; fuzzy objectives; no staged budgets'),
 ('aras2008ijpe', 'article', 'Aras, N. and Aksen, D.', 2008, 'Locating collection centers for distance- and incentive-dependent returns', 'International Journal of Production Economics', '111(2):316-333', '10.1016/j.ijpe.2007.01.015', 'AB', '2026-12-03',
  'reverse logistics drop-off', 'returns depend on distance to centre and incentive (deposit-like)', 'established', 'deterministic return function; no machine capacity bundles or expansion'),
 ('aras2008ejor', 'article', 'Aras, N. and Aksen, D. and Tanugur, A. G.', 2008, 'Locating collection centers for incentive-dependent returns under a pick-up policy with capacitated vehicles', 'European Journal of Operational Research', '191(3):1223-1240', '', 'MD', '2026-12-05',
  'reverse logistics', 'incentive-dependent returns', 'established', 'pick-up policy, not drop-off machines; title to recheck'),
 ('huff1964', 'article', 'Huff, D. L.', 1964, 'Defining and Estimating a Trading Area', 'Journal of Marketing', '28(3):34-38', '10.1177/002224296402800307', 'MD', '2026-12-06',
  'spatial interaction', 'origin of the probabilistic attraction model used for MNL/size elasticity', 'established', 'behavioural model only'),
 ('benati2002', 'article', 'Benati, S. and Hansen, P.', 2002, 'The maximum capture problem with random utilities: Problem formulation and algorithms', 'European Journal of Operational Research', '143(3):518-530', '', 'MD', '2026-12-06',
  'choice-based location', 'MNL maximum capture', 'established', 'uncapacitated, single budget'),
 ('legault2025', 'article', 'Legault, R. and Frejinger, E.', 2025, 'A Model-Free Approach for Solving Choice-Based Competitive Facility Location Problems Using Simulation and Submodularity', 'INFORMS Journal on Computing', '37(3):603-622', '10.1287/ijoc.2023.0280', 'AB', '2026-12-06',
  'choice-based location, SAA', 'simulation/SAA of random-utility demand turned into MCLP', 'established', 'no capacities/congestion; same SAA idea as our training objective'),
 ('depalma2007', 'article', 'de Palma, A. and Picard, N. and Waddell, P.', 2007, 'Discrete choice models with capacity constraints: an empirical analysis of the housing market of the greater Paris region', 'Journal of Urban Economics', '62(2):204-230', '10.1016/j.jue.2007.02.007', 'MD', '2026-12-03',
  'capacity-constrained choice', 'basis of ca_mnl (capacity-adjusted choice)', 'established', 'econometric, not location optimisation'),
 ('kleywegt2002', 'article', 'Kleywegt, A. J. and Shapiro, A. and Homem-de-Mello, T.', 2002, 'The sample average approximation method for stochastic discrete optimization', 'SIAM Journal on Optimization', '12(2):479-502', '10.1137/S1052623499363220', 'MD', '2026-12-05',
  'SAA', 'SAA training objective', 'established', 'method'),
 ('khuller1999', 'article', 'Khuller, S. and Moss, A. and Naor, J.', 1999, 'The budgeted maximum coverage problem', 'Information Processing Letters', '70(1):39-45', '10.1016/S0020-0190(99)00031-9', 'AB', '2026-12-03',
  'budgeted greedy', 'ratio greedy + best single safeguard', 'established', 'G2mod bound is the same knapsack-type argument'),
 ('church1974', 'article', 'Church, R. and ReVelle, C.', 1974, 'The maximal covering location problem', 'Papers of the Regional Science Association', '32(1):101-118', '10.1007/BF01942293', 'MD', '2026-12-06',
  'covering location', 'classical MCLP baseline', 'established', ''),
 ('correia2003', 'article', 'Correia, I. and Captivo, M. E.', 2003, 'A Lagrangian heuristic for a modular capacitated location problem', 'Annals of Operations Research', '122(1-4):141-161', '', 'MD', '2026-12-06',
  'modular capacity', 'capacity in discrete modules = machines per site', 'established', 'cost-min allocation, no behaviour'),
 ('jena2015', 'article', 'Jena, S. D. and Cordeau, J.-F. and Gendron, B.', 2015, 'Dynamic Facility Location with Generalized Modular Capacities', 'Transportation Science', '49(3):484-499', '10.1287/trsc.2014.0575', 'AB', '2026-12-06',
  'dynamic modular capacity', 'multi-period capacity expansion with modules', 'established', 'known demand schedule; no budget uncertainty regret'),
 ('albareda2009', 'article', 'Albareda-Sambola, M. and Fernandez, E. and Hinojosa, Y. and Puerto, J.', 2009, 'The multi-period incremental service facility location problem', 'Computers & Operations Research', '36(5):1356-1375', '10.1016/j.cor.2008.02.010', 'AB', '2026-12-06',
  'incremental location', 'facilities added over time, never closed', 'established', 'deterministic horizon; coverage'),
 ('snyder2006', 'article', 'Snyder, L. V.', 2006, 'Facility location under uncertainty: a review', 'IIE Transactions', '38(7) (pages reported as 537-554 and 547-564 by different indexes; RECHECK)', '10.1080/07408170500216480', 'AB', '2026-12-06',
  'review', 'stochastic and robust/regret location', 'established', ''),
 ('mcgarvey2022', 'article', 'McGarvey, R. G. and Thorsen, A.', 2022, 'Nested-solution facility location models', 'Optimization Letters', '16(2):497-514', '10.1007/s11590-021-01759-4', 'FT', '2026-12-03',
  'nested location / regret', 'nested p-median with expected and max regret vs independent optima', 'closest to ER', 'p-median distance, cardinality not budget; no capacity, no fixed charge, no behaviour'),
 ('brandstetter2024', 'misc', 'Brandstetter, C. and Sinnl, M.', 2024, 'The nested p-center problem', 'arXiv', '2409.11346', 'arXiv:2409.11346', 'FT', '2026-12-05',
  'nested location / relative regret', 'relative regret (d(J^h)-d*)/d* and min-max relative regret over nested levels', 'closest to ER', 'p-center objective, cardinality levels; ER is the same ratio form for a capacitated collection objective with budgets'),
 ('hochbaum2009', 'article', 'Hochbaum, D. S.', 2009, 'Dynamic evolution of economically preferred facilities (title RECHECK)', 'European Journal of Operational Research', '193(3):649-659', '', 'AB', '2026-12-03',
  'incremental budgets', 'greedy lock-in under growing budget; nested frontier breakpoints', 'closest to D', 'general selection; no behaviour/capacity'),
 ('kocmorton2015', 'article', 'Koc, A. and Morton, D. P.', 2015, 'Prioritization via Stochastic Optimization', 'Management Science', '61(3):586-603', '10.1287/mnsc.2013.1865', 'AB', '2026-12-06',
  'priority lists under uncertain budget', 'rank-ordered list vs portfolio under uncertain resources; applied to facility location', 'closest to D', 'stochastic IP of priority list; our P4/EX policies are sequential under budget paths, objective differs'),
 ('bernstein2022', 'article', 'Bernstein, A. and Disser, Y. and Gross, M. and Himburg, S.', 2022, 'General bounds for incremental maximization', 'Mathematical Programming', '191(2):953-979', '10.1007/s10107-020-01576-0', 'AB', '2026-12-06',
  'incremental maximisation', 'competitive ratio of nested solutions vs optimum at every cardinality', 'closest to ER', 'worst-case ratio theory, cardinality; ER is an empirical, exact, budget-based analogue'),
 ('disser2017', 'article', 'Disser, Y. and Klimm, M. and Megow, N. and Stiller, S.', 2017, 'Packing a Knapsack of Unknown Capacity', 'SIAM Journal on Discrete Mathematics', '31(3):1477-1497', '10.1137/16M1070049', 'AB', '2026-12-06',
  'unknown capacity / universal policies', 'universal order robust for every capacity (factor 2)', 'closest to D', 'linear values; our budget is the unknown capacity, objective is behavioural'),
 ('thielen2016', 'article', 'Thielen, C. and Tiedemann, M. and Westphal, S.', 2016, 'The online knapsack problem with incremental capacity', 'Mathematical Methods of Operations Research', '83(2):207-242', '10.1007/s00186-015-0526-9', 'AB', '2026-12-06',
  'incremental capacity', 'capacity grows each period, online items', 'related', 'online item arrival, not location'),
 ('bienstock2013', 'misc', 'Bienstock, D. and Sethuraman, J. and Ye, C.', 2013, 'Approximation algorithms for the incremental knapsack problem via disjunctive programming', 'arXiv', '1311.4563', 'arXiv:1311.4563', 'AB', '2026-12-06',
  'incremental knapsack', 'capacity B_t grows, items never removed', 'related', 'known capacity path'),
 ('brill1982', 'article', 'Brill, E. D. and Chang, S.-Y. and Hopkins, L. D.', 1982, 'Modeling to Generate Alternatives: The HSJ Approach and an Illustration Using a Problem in Land Use Planning', 'Management Science', '28(3):221-235', '10.1287/mnsc.28.3.221', 'AB', '2026-12-06',
  'near-optimal alternatives', 'generate near-optimal, maximally different solutions', 'closest to B', 'B (accessibility spread among near-optimal networks) is an MGA-type question'),
 ('gale1957', 'article', 'Gale, D.', 1957, 'A theorem on flows in networks', 'Pacific Journal of Mathematics', '7(2):1073-1082', '10.2140/pjm.1957.7.1073', 'AB', '2026-12-06',
  'supply-demand feasibility', 'basis of capacity-bound certificates (max-flow / Hall-type)', 'established', 'used for upper bounds only'),
]
assert 20 <= len(R) <= 30, len(R)
H = ['key', 'type', 'authors', 'year', 'title', 'venue', 'volume_pages', 'doi_or_id', 'access_level', 'verified_on', 'theme', 'relation_to_DOA_OPT', 'closest_to', 'precise_difference']
with open(OUT / 'LITERATURE_COMPARISON_MATRIX.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(H)
    for r in R: w.writerow(r)

bib = []
for r in R:
    k, t, a, y, ti, ve, vp, doi, acc, ver = r[:10]
    fld = {'author': a, 'title': '{' + ti + '}', 'year': str(y)}
    if t == 'article': fld['journal'] = ve
    elif t == 'incollection': fld['booktitle'] = ve
    else: fld['howpublished'] = ve
    fld['note'] = f'{vp}; access={ {"FT":"full text read","AB":"abstract/publisher page only","MD":"bibliographic metadata only"}[acc]}; verified {ver}'
    if doi.startswith('10.'): fld['doi'] = doi
    elif doi: fld['eprint'] = doi.replace('arXiv:', ''); fld['archivePrefix'] = 'arXiv'
    bib.append(f'@{t}{{{k},\n' + ',\n'.join(f'  {kk} = {{{vv}}}' for kk, vv in fld.items()) + '\n}')
(OUT / 'REFERENCES.bib').write_text('\n\n'.join(bib) + '\n', encoding='utf-8')

rules = [
 ('2204A_CALL_2026_2027', 'TÜBİTAK BİDEB 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması 2026-2027 çağrı metni', 'https://tubitak.gov.tr (2204-A program page)', 'read', '2026-12-06', '§4.1.7 projects must come from the students\' own original ideas; no AI clause'),
 ('2204A_PROJECT_GUIDE', '2204-A proje hazırlama kılavuzu', 'https://tubitak.gov.tr (2204-A program page)', 'read', '2026-12-06', 'student must carry out the project; no excessive expert help; supporters must be declared; plagiarism -> 3-year ban'),
 ('2204A_EVAL_CRITERIA_2025', '2204-A değerlendirme ölçütleri (2025)', 'https://tubitak.gov.tr (2204-A program page)', 'read', '2026-12-06', 'pre-evaluation and exhibition weights; elimination if not developed by the team'),
 ('TUBITAK_GENAI_GUIDE_v04', 'TÜBİTAK guideline on generative AI use in applications (v04, English)', 'https://tubitak.gov.tr', 'read', '2026-12-06', 'significant use incl. code generation and data analysis must be disclosed; applicant responsible'),
]
man = {'generated': '2026-12-06', 'scope': 'F02 literature and rule sources; copyrighted articles are not redistributed (bibliographic record + notes + stable link only)',
       'access_legend': {'FT': 'full text read (relevant sections)', 'AB': 'abstract or publisher landing page read', 'MD': 'bibliographic metadata only'},
       'literature': [dict(zip(H, r)) for r in R],
       'competition_and_policy_sources': [dict(zip(['id', 'title', 'location', 'status', 'accessed', 'used_for'], x)) for x in rules],
       'counts': {'references': len(R), 'FT': sum(r[8] == 'FT' for r in R), 'AB': sum(r[8] == 'AB' for r in R), 'MD': sum(r[8] == 'MD' for r in R)}}
(OUT / 'SOURCE_MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding='utf-8')
print(man['counts'])
