"""E05 Turkish HTML report (standalone). Usage: PYTHONPATH=src:scripts/collab python3 scripts/collab/e05_html.py OUT.html"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from e04_real import case

root = Path('results/collaboration/E05'); tab = root / 'tables'
c = case('Muratpaşa', 'C2')
R = {p: json.load(open(root / 'run_real' / f'C2_{p}.json')) for p in ('P2', 'P4', 'REF') if (root / 'run_real' / f'C2_{p}.json').exists()}
name = lambda j: str(c.sites.name[j]) if c.sites.name[j] == c.sites.name[j] else '(adsız)'


def sites_seq(s1, s2):
    s1, s2 = np.asarray(s1), np.asarray(s2)
    out = []
    for j in np.nonzero(s2.sum(1) > 0)[0]:
        out.append(dict(lat=float(c.sites.lat[j]), lon=float(c.sites.lon[j]), old=int(s1[j].sum()), new=int(s2[j].sum() - s1[j].sum()), ref=0,
                        name=name(j), cls=str(c.sites.site_class[j]), slots=int(c.sites.max_machines[j])))
    return out


def sites_ref(d):
    d = np.asarray(d)
    return [dict(lat=float(c.sites.lat[j]), lon=float(c.sites.lon[j]), old=0, new=0, ref=int(d[j].sum()), name=name(j), cls=str(c.sites.site_class[j]),
                 slots=int(c.sites.max_machines[j])) for j in np.nonzero(d.sum(1) > 0)[0]]


demo_eval = json.load(open(tab / 'E05_real_C2_demo_eval.json')) if (tab / 'E05_real_C2_demo_eval.json').exists() else {}
maps, demo = [], []
lab = {'P2': 'Miyop SABIO (P2): her seferinde o anki en iyi', 'P4': 'Geleceğe uyumlu SABIO (P4)'}
for p in ('P2', 'P4'):
    if p in R and 'demo' in R[p]['seq']:
        s1, s2 = R[p]['seq']['demo']
        e = demo_eval.get(f'{p}_stage3', {})
        maps.append(dict(label=lab[p], stats=f"1. aşama {int(np.asarray(s1).sum())} makine → sonra {int(np.asarray(s2).sum())} makine", sites=sites_seq(s1, s2)))
        for st, d in (('stage1', s1), ('stage3', s2)):
            e = demo_eval.get(f'{p}_{st}', {})
            demo.append(dict(label=f"{p} — {'20 birim (1. aşama)' if st == 'stage1' else '40 birim (ek bütçe sonrası)'}", **{k: e.get(k) for k in ('machines', 'sites', 'F_train', 'mnl', 'decay', 'logistic', 'PA15')}))
if 'REF' in R:
    d = R['REF']['refs'].get('40')
    maps.append(dict(label='Sıfırdan 40 birimlik referans (G4)', stats=f"{int(np.asarray(d).sum())} makine", sites=sites_ref(d)))
    for k, l in (('REF_G4_40', 'Sıfırdan 40 birim (G4)'), ('REF_G5_40', 'Sıfırdan 40 birim (önce kapasite, G5)')):
        e = demo_eval.get(k, {})
        if e:
            demo.append(dict(label=l, **{x: e.get(x) for x in ('machines', 'sites', 'F_train', 'mnl', 'decay', 'logistic', 'PA15')}))
demotext = Path(root / 'demo_text_tr.html').read_text(encoding='utf-8') if (root / 'demo_text_tr.html').exists() else ''
ER = pd.read_csv(tab / 'E05_dyn_ER_long.csv')
pfc = [dict(delta=d, pfc=float(ER[ER.variant == 'greenfield'][f'PFC_{k}'].mean()), loss=float(ER[ER.variant == 'greenfield'][f'loss_{k}'].mean()))
       for d, k in ((0.0, '0.0'), (0.01, '0.01'), (0.025, '0.025'), (0.05, '0.05'), (0.1, '0.1'))]
g = ER[ER.variant == 'greenfield']
regt = [dict(label='Tümü', er=float(g.ER_star_max.mean()), e1=float(g.E1.mean()))]
for col, vals, tr in (('regime', ['scarcity', 'transition', 'access'], {'scarcity': 'Kapasite kıt', 'transition': 'Geçiş', 'access': 'Erişim kıt'}),
                      ('stratum', ['manual', 'type'], {'manual': 'Tek makine türü', 'type': 'İki makine türü'}),
                      ('pattern', ['clustered', 'dispersed'], {'clustered': 'Toplu nüfus', 'dispersed': 'Dağınık nüfus'})):
    for v in vals:
        x = g[g[col] == v]; regt.append(dict(label=tr[v], er=float(x.ER_star_max.mean()), e1=float(x.E1.mean())))
for fc in (0.0, 1.0):
    x = g[g.fc == fc]; regt.append(dict(label=f'Açılış maliyeti / makine maliyeti = {fc:g}', er=float(x.ER_star_max.mean()), e1=float(x.E1.mean())))
P = pd.read_csv(tab / 'E05_dyn_policy_long.csv'); PA = pd.read_csv(tab / 'E05_dyn_paths_long.csv')
gg = P[P.variant == 'greenfield']
nf = PA[(PA.path == 'none') & (PA.variant == 'greenfield')].pivot_table(index='seed', columns='policy', values='cum')
pn = {'EX': 'Kesin en iyi uyarlanır politika (EX)', 'MYO': 'Her seferinde kesin en iyi (miyop, MYO)', 'P4': 'Geleceğe uyumlu SABIO (P4)',
      'P5': 'Kayan ufuk (P5)', 'P2': 'Miyop SABIO (P2)', 'P6': 'Önce kapasite (P6)', 'P1': 'Tekli açgözlü (P1)', 'P3': 'Sabit sıra (P3)'}
pol = [dict(label=v, gap=float(gg[gg.policy == k].gap_EX.mean()), worst=float(gg[gg.policy == k].worst_regret.mean()),
            none=float(((nf[k] - nf['MYO']) / nf['MYO']).mean()) if k in nf else None) for k, v in pn.items()]
real = dict(policies=[], paths=[], cum={}, names={'P2': 'Miyop SABIO', 'P4': 'Geleceğe uyumlu', 'P5': 'Kayan ufuk', 'P6': 'Önce kapasite'},
            pathnames={'none': 'Ek para yok (20+0+0)', 'gradual': 'Kademeli (20+10+10)', 'early': 'Erken büyük (20+60+0)', 'late': 'Geç büyük (20+0+60)',
                       'irregular': 'Düzensiz (20+5+55)', 'demo': 'Gösteri (20+20)'})
if (tab / 'E05_real_C2_paths.csv').exists():
    rp = pd.read_csv(tab / 'E05_real_C2_paths.csv')
    real['policies'] = [p for p in ('P2', 'P4', 'P5', 'P6') if p in set(rp.policy)]
    real['paths'] = [p for p in ('none', 'gradual', 'early', 'late', 'irregular', 'demo') if p in set(rp.path)]
    for _, r in rp.iterrows():
        real['cum'].setdefault(r.path, {})[r.policy] = r.cum
erint = []
if (tab / 'E05_real_C2_ER_intervals.csv').exists():
    ei = pd.read_csv(tab / 'E05_real_C2_ER_intervals.csv')
    for _, r in ei.iterrows():
        erint.append(dict(policy=real['names'].get(r.policy, r.policy), B=int(r.B), lb=r.ER_lb, hat=r.ER_hat, ub=r.ER_ub))
cex = [dict(t='Bugünün en iyisi, yarının engeli olabilir', d='A noktası ucuz ve tek makinelik, B noktası pahalı ama 3 makinelik. 2 birimle en iyisi A. Bütçe 4 olunca en iyi plan B\'ye 3 makine koymak; A kurulmuş olduğu için buna ulaşılamıyor ve %22 kaybediliyor. Bugün B\'ye 1 makine koymak bugün %25 kaybettirir ama gelecekte hiç kaybettirmez.'),
       dict(t='En çok kapasite her zaman en iyisi değil', d='Uzak ve açılışı bedava bir noktaya 2 makine koymak kapasiteyi en çoğa çıkarır, ama şehir merkezine 1 makine daha çok kap toplar. Bütçe artınca uzak başlangıç %55 geride kalır.'),
       dict(t='Bugün büyük paket, yarın sıkışma', d='X noktasını doldurmak bugün en iyisi. Ama açılışı pahalı W noktası büyük bütçede çok daha değerli; X dolu olduğunda W\'ye para yetmez. Bütçe 6 olursa %33, 7 olursa %18 kayıp.'),
       dict(t='Fazla esneklik bugünü bozar', d='Geleceğe en uyumlu başlangıcı seçmek, ek para hiç gelmezse kalıcı kayıptır. Sentetik deneylerde %10 fedakârlığa izin veren kural, ek para gelmeyen yolda ortalama %2,6, en kötü %9,9 kaybettirdi.'),
       dict(t='Doğru başlangıç, beklenen bütçeye bağlıdır', d='Aynı örnekte gelecek bütçe 4 sanılıyorsa X doldurulmalı, 6 sanılıyorsa hiç harcamamak (parayı saklamak), 7 sanılıyorsa X\'e tek makine en iyisi. Sentetik örneklerin %35–42\'sinde varsayılan bütçe aralığı en iyi başlangıcı değiştirdi.'),
       dict(t='Önerdiğimiz kuralın da zayıf yanı var', d='En-kötü pişmanlığı en aza indiren kural olasılıklara bakmaz. Ek para gelme olasılığı düşükse, bugünü en iyi yapan plan beklenen toplamada daha iyidir (örnekte 3,96 ile 3,42).')]
html = open('scripts/collab/e05_template.html', encoding='utf-8').read().replace('__DATA__', json.dumps(dict(maps=maps, demo=demo, demotext=demotext, pfc=pfc, regt=regt, pol=pol, real=real, erint=erint, cex=cex), default=float))
Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[1]).write_text(html, encoding='utf-8'); print('ok', len(html) // 1024, 'KB')
