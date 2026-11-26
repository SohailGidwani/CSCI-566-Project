"""Build poster v2: dark, question-first poster (page 1) plus two backup pages, 16 x 10 in each.

Wording: poster/poster_v2_text.yaml. Numbers are filled from logged run metrics, claims are checked against recorded
gates, and every text element must be >= 20 pt, inside the page and >= 4.5:1 contrast against its background.
Design: notes/poster-v2-design.md. No model is loaded or executed.

python3 -m scripts.build_poster_v2           -> poster/poster_v2.pdf, poster/poster_v2_page{1,2,3}.png, manifest
python3 -m scripts.build_poster_v2 --check   -> verify outputs and sources against the manifest
"""
import json
from pathlib import Path
import re
import sys

from scripts.build_poster import ASSET_DPI,H,MIN_CONTRAST,MIN_PT,PREVIEW_DPI,W,Layout,contrast,dig,image,overlaps
from scripts.final_figures import Evidence,sha
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle,FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.runtime import ROOT,LEAD,Run,write_json

BG,CREAM,SOFT,MUTED='#1D1C1A','#F1ECE2','#E4DED2','#ABA498'
ACCENT,SKY,BAR,BAR_EDGE='#E3875C','#86BBE6','#5E5951','#8C867C'
STYLES={'plain':dict(color=SOFT),'bold':dict(color=CREAM,weight='bold'),'muted':dict(color=MUTED),
    's3':dict(color=SKY,weight='bold'),'latin':dict(color=ACCENT,weight='bold'),'accent':dict(color=ACCENT),
    'italic':dict(color=ACCENT,style='italic'),'title':dict(color=CREAM)}
SERIF,SANS='DejaVu Serif','DejaVu Sans'
EDGE_IN=.3
RUNS=dict(retrieval='20261118-210158-b3642ee4',audit='20261119-121842-6ff8f7dd',graph='20261120-121102-80d334cb',
    sequence='20261124-122911-08e5cf20',structured='20261118-202943-68fbf2ce')
C=('conditions',)
VALUES={
    'c_train_n':('graph',C+('parallel','final','train','examples')),
    'c_id_n':('graph',C+('parallel','final','validation_id','examples')),
    'c_s3_k1':('graph',C+('parallel','final','validation_id','by_depth','1','loops','8','correct')),
    'c_k1_n':('graph',C+('parallel','final','validation_id','by_depth','1','examples')),
    'r_orig':('retrieval',('views','original','both_correct')),
    'r_orig_n':('retrieval',('views','original','families')),
    'r_names':('retrieval',('views','entity_names','both_correct')),
    'r_order':('retrieval',('views','edge_order','both_correct')),
}
GATES=[('retrieval',('confirmation_gate_passed',),True),('graph',('candidate_gate_passed',),False),
    ('graph',('halting_head_trained',),False),('audit',('gate','all_depths_passed'),False),
    ('structured',('candidate_gate_passed',),True),
    ('sequence',('learning_gate_by_condition','parallel'),False),('sequence',('learning_gate_by_condition','sequential'),False)]
SAME=[(C+('parallel','final','train','examples'),C+('sequential','final','train','examples')),
    (C+('parallel','final','validation_id','examples'),C+('sequential','final','validation_id','examples'))]
ASSETS=ROOT/'poster/overview'


def fill(spec,e,root=ROOT):
    values={}
    for key,(alias,path) in VALUES.items():
        v=e.number('poster_v2',key,alias,path)
        if v!=round(v):raise ValueError(f'{key} should be a count')
        values[key]=dict(text=f'{round(v):,}',value=v,run=RUNS[alias],pointer='/'+'/'.join(map(str,path)))
    for alias,path,expected in GATES:
        if dig(e.read(alias),path) is not expected:raise ValueError(f'Poster claim does not match recorded gate: {alias} {path}')
    for a,b in SAME:
        if dig(e.read('graph'),a)!=dig(e.read('graph'),b):raise ValueError(f'Caption assumes {a} == {b}')
    for view,d in e.read('retrieval')['views'].items():   # "Already correct after one loop", every view
        if d['correct_by_loop'][0]!=d['examples']:raise ValueError(f'034 {view} not fully correct at loop 1')
    config=yaml.safe_load((root/f'runs/{RUNS["structured"]}/config.yaml').read_text())['data']
    if (config['train_depths'],config['validation_depths'])!=([1],[1]):raise ValueError('033 is described as depth-one only')
    text=json.dumps(spec,ensure_ascii=False)
    used=set(re.findall(r'\{\{(\w+)\}\}',text))
    if used!=set(values):raise ValueError(f'Placeholder mismatch: {sorted(used^set(values))}')
    return json.loads(re.sub(r'\{\{(\w+)\}\}',lambda m:values[m.group(1)]['text'],text)),values


def page():
    fig=plt.figure(figsize=(W,H));fig.patch.set_facecolor(BG);return fig,Layout(fig,styles=STYLES,bg=BG)


def axes(fig,x,y,w,h):
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H]);ax.set_facecolor(BG);ax.axis('off');return ax


def audit_text(fig,name):
    """Every visible text: >= MIN_PT, contrast vs the page, and >= EDGE_IN from the page edge."""
    fig.canvas.draw();r=fig.canvas.get_renderer();d=fig.dpi;smallest=99;boxes=[]
    for t in fig.findobj(match=matplotlib.text.Text):
        if not (t.get_visible() and t.get_text().strip()):continue
        if t.get_fontsize()<MIN_PT:raise ValueError(f'{name}: {t.get_text()!r} is {t.get_fontsize()} pt')
        c=matplotlib.colors.to_hex(t.get_color())
        if contrast(c,BG)<MIN_CONTRAST:raise ValueError(f'{name}: {t.get_text()!r} contrast {contrast(c,BG):.2f}')
        b=t.get_window_extent(r)
        if min(b.x0,b.y0,fig.bbox.width-b.x1,fig.bbox.height-b.y1)<EDGE_IN*d:raise ValueError(f'{name}: {t.get_text()!r} too close to the page edge')
        smallest=min(smallest,t.get_fontsize());boxes.append((b,t.get_text()))
    for i,(a,ta) in enumerate(boxes):   # actual rendered extents, so spilled tick labels are caught too
        for b,tb in boxes[i+1:]:
            if min(a.x1,b.x1)-max(a.x0,b.x0)>1 and min(a.y1,b.y1)-max(a.y0,b.y0)>1:
                raise ValueError(f'{name}: text {ta!r} overlaps {tb!r}')
    return smallest


def loops(ax):
    """Thinking steps: three taken, one highlighted 'stop here?', three fading, then a question mark."""
    ax.set_xlim(0,6.8);ax.set_ylim(0,1.55);ax.set_aspect('equal')
    xs=[.3+.72*i for i in range(7)]
    for i,x in enumerate(xs):
        if i<3:ax.add_patch(Circle((x,1.0),.27,facecolor=CREAM,edgecolor=CREAM,lw=2.5))
        elif i==3:ax.add_patch(Circle((x,1.0),.27,facecolor=ACCENT,edgecolor=ACCENT,lw=2.5))
        else:
            k=i-4;ax.add_patch(Circle((x,1.0),.27,facecolor='none',edgecolor=CREAM,lw=2.5,alpha=[.75,.5,.3][k],linestyle=(0,[(5,5),(3,6),(2,8)][k])))
    ax.text(5.05,1.0,'?',fontsize=60,family=SERIF,color=ACCENT,va='center',ha='left')
    ax.text(.03,.32,'loop 1',fontsize=20,family=SANS,color=MUTED,va='center',ha='left')
    ax.text(xs[3],.32,'stop here?',fontsize=20,family=SANS,color=ACCENT,va='center',ha='center')
    ax.text(xs[6]+.25,.32,'or keep going?',fontsize=20,family=SANS,color=MUTED,va='center',ha='center')


def chart(ax,e):
    """Run 037 cap-8 accuracy; the same 28 source pointers as gallery Figure 01."""
    train=[];valid=[];base=[]
    for condition in ('parallel','sequential'):
        for role in ('selected','final'):
            a=C+(condition,role,'train');b=C+(condition,role,'validation_id')
            train.append(e.accuracy('poster_v2_chart',f'{condition} {role} train','graph',a+('loops','8','accuracy'),a+('loops','8','correct'),a+('examples',)))
            valid.append(e.accuracy('poster_v2_chart',f'{condition} {role} validation','graph',b+('loops','8','accuracy'),b+('loops','8','correct'),b+('examples',)))
            base.append(e.number('poster_v2_chart',f'{condition} {role} training-majority accuracy','graph',b+('constant_accuracy',)))
    ax.axis('on');x=np.arange(4);w=.36
    ax.bar(x-w/2,np.array(train)*100,w,color=BAR,edgecolor=BAR_EDGE,linewidth=1.2)
    ax.bar(x+w/2,np.array(valid)*100,w,color=SKY,edgecolor=SKY)
    for i,(t,v,b0) in enumerate(zip(train,valid,base)):
        ax.text(i-w/2,t*100+3,f'{t*100:.0f}',ha='center',va='bottom',fontsize=20,color=SOFT,family=SANS)
        ax.text(i+w/2,v*100+3,f'{v*100:.0f}',ha='center',va='bottom',fontsize=20,color=CREAM,family=SANS,fontweight='bold')
        ax.hlines(b0*100,i-.44,i+.44,color=ACCENT,linestyle=(0,(4,3)),linewidth=2.4)
    ax.set_ylim(0,118);ax.set_xlim(-.6,3.6);ax.set_yticks([])
    ax.set_xticks(x,['S3\nselected','S3\nfinal','Latin\nselected','Latin\nfinal'])
    ax.tick_params(axis='x',length=0,labelsize=20,labelcolor=SOFT,pad=8)
    for side in ('top','right','left'):ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(BAR_EDGE)
    for t in ax.get_xticklabels():t.set_family(SANS)


def panel(fig,name,x,y,pad=.15):
    """A white card behind a white-background asset; x, y are where the card starts."""
    w,h=[v/ASSET_DPI for v in plt.imread(ASSETS/f'{name}.png').shape[1::-1]]
    fig.add_artist(FancyBboxPatch((x/W,1-(y+h+2*pad)/H),(w+2*pad)/W,(h+2*pad)/H,boxstyle='round,pad=0,rounding_size=0.006',
        transform=fig.transFigure,facecolor='white',edgecolor='none',zorder=-1))   # behind the image axes
    ax=fig.add_axes([(x+pad)/W,1-(y+pad+h)/H,w/W,h/H]);ax.imshow(plt.imread(ASSETS/f'{name}.png'),interpolation='none');ax.axis('off')
    return dict(name=name,x=x,y=y,w=w+2*pad,h=h+2*pad,scale=1.0,sha256=sha(ASSETS/f'{name}.png'))


def visible(png,imgs):
    """Each card must show the asset's ink, not just white (a card drawn over its image would pass every other guard)."""
    from PIL import Image
    with Image.open(png) as im:
        g=np.asarray(im.convert('L'))
    for i in imgs:
        x0,y0=int(i['x']*PREVIEW_DPI),int(i['y']*PREVIEW_DPI);x1,y1=int((i['x']+i['w'])*PREVIEW_DPI),int((i['y']+i['h'])*PREVIEW_DPI)
        if (g[y0:y1,x0:x1]<128).mean()<.01:raise ValueError(f'{i["name"]} is not visible on its card')


def page1(s,e):
    fig,lay=page()
    lay.block('byline',[[{'muted':s['byline']}]],box=(.6,.5,14.8,.42),size=20,single=True)
    lay.block('question',[[{'title':s['question']}]],box=(.6,1.15,6.9,3.6),size=56,family=SERIF,leading=1.08)
    loops(axes(fig,.6,4.85,6.8,1.55))
    lay.block('lede',s['lede'],box=(.6,6.75,6.9,2.0),size=22)
    lay.block('did',[[{'italic':s['did']}]],box=(8.1,1.15,7.3,.75),size=40,family=SERIF,single=True)
    lay.block('answer',[[{'bold':s['answer']}]],box=(8.1,2.0,7.3,.95),size=26)
    ax=fig.add_axes([8.1/W,1-5.6/H,7.3/W,2.6/H]);ax.set_facecolor(BG);chart(ax,e)
    lay.block('caption',s['caption'],box=(8.1,6.55,7.3,1.45),size=20,color=MUTED,gap=.06)
    lay.block('worked',s['worked'],box=(8.1,8.05,7.3,.8),size=22)
    lay.block('end',[[{'bold':s['end']}]],box=(8.1,8.85,7.3,.85),size=24)
    overlaps([(*b['box'],b['name']) for b in lay.placed]+[(.6,4.85,6.8,1.55,'loops'),(8.1,3.0,7.3,3.45,'chart')])
    return fig,lay


def page2(s):
    fig,lay=page()
    lay.block('task_heading',[[{'title':s['task_heading']}]],box=(.6,.6,14.8,.75),size=40,family=SERIF,single=True)
    imgs=[panel(fig,'operator_example',.6,1.6),panel(fig,'model_sketch',6.95,1.6)]
    lay.block('task_facts',s['task_facts'],box=(6.95,4.75,8.45,3.4),size=22,gap=.14)
    lay.block('task_note',s['task_note'],box=(.6,6.4,5.85,2.2),size=20)
    overlaps([(*b['box'],b['name']) for b in lay.placed]+[(i['x'],i['y'],i['w'],i['h'],i['name']) for i in imgs])
    return fig,lay,imgs


def page3(s):
    fig,lay=page()
    lay.block('win_heading',[[{'title':s['win_heading']}]],box=(.6,.6,14.8,.75),size=40,family=SERIF,single=True)
    lay.block('win_number',[[{'accent':s['win_number']}]],box=(.6,1.6,14.8,1.9),size=120,family=SERIF,single=True,leading=1.0)
    lay.block('win_body',s['win_body'],box=(.6,3.75,12.5,3.1),size=26,gap=.18)
    lay.block('win_caveat',s['win_caveat'],box=(.6,7.2,13.0,2.1),size=22)
    overlaps([(*b['box'],b['name']) for b in lay.placed])
    return fig,lay


def build_v2(out_dir,e=None,root=ROOT):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True);e=e or Evidence(root,RUNS)
    spec,values=fill(yaml.safe_load((root/'poster/poster_v2_text.yaml').read_text()),e,root)
    with plt.rc_context({'pdf.fonttype':42}):
        f1,l1=page1(spec,e);f2,l2,imgs=page2(spec);f3,l3=page3(spec)
        pages=[('page1',f1,l1),('page2',f2,l2),('page3',f3,l3)]
        smallest=min(audit_text(f,n) for n,f,_ in pages)
        with PdfPages(out_dir/'poster_v2.pdf',metadata={'Title':'Can a neural network learn how long to think?'}) as pdf:
            for n,f,_ in pages:
                pdf.savefig(f,facecolor=BG);f.savefig(out_dir/f'poster_v2_{n}.png',dpi=PREVIEW_DPI,facecolor=BG);plt.close(f)
        visible(out_dir/'poster_v2_page2.png',imgs)
    words=sum(len(re.sub(r'\{.*?\}','',' '.join(t if isinstance(t,str) else next(iter(t.values())) for t in p)).split())
        for k in ('lede','caption','worked') for p in spec[k])+sum(len(spec[k].split()) for k in ('question','did','answer','end'))
    outputs=['poster_v2.pdf']+[f'poster_v2_{n}.png' for n,_,_ in pages]
    return dict(values=values,gates=[dict(run=RUNS[a],pointer='/'+'/'.join(p),expected=x) for a,p,x in GATES],
        chart_values=[dict(pointer=r['pointer'],value=r['value']) for r in e.records if r['figure']=='poster_v2_chart'],
        text_blocks={n:l.placed for n,_,l in pages},images=imgs,page1_words=words,min_text_pt=smallest,
        min_contrast=MIN_CONTRAST,page_inches=[W,H],pages=3,source_files=e.sources,
        spec_sha256=sha(root/'poster/poster_v2_text.yaml'),builder_sha256=sha(__file__),
        layout_sha256=sha(root/'scripts/build_poster.py'),outputs={n:sha(out_dir/n) for n in outputs},model_executions=0)


def check_v2(root=ROOT,out_dir=None):
    root=Path(root);out_dir=Path(out_dir or root/'poster');m=json.loads((out_dir/'poster_v2_manifest.json').read_text())
    if sha(Path(__file__))!=m['builder_sha256'] or sha(root/'scripts/build_poster.py')!=m['layout_sha256']:raise ValueError('Builder changed since export')
    if sha(root/'poster/poster_v2_text.yaml')!=m['spec_sha256']:raise ValueError('Poster wording changed since export; rebuild')
    for rel,v in m['source_files'].items():
        if sha(root/rel)!=v:raise ValueError(f'Source changed: {rel}')
    for img in m['images']:
        if sha(ASSETS/f'{img["name"]}.png')!=img['sha256']:raise ValueError(f'Asset changed: {img["name"]}')
    for n,v in m['outputs'].items():
        if sha(out_dir/n)!=v:raise ValueError(f'Output changed: {n}')
    for key,v in m['values'].items():
        if dig(json.loads((root/f'runs/{v["run"]}/metrics.json').read_text()),v['pointer'].strip('/').split('/'))!=v['value']:raise ValueError(f'Value mismatch: {key}')
    metrics=json.loads((root/f'runs/{RUNS["graph"]}/metrics.json').read_text())
    for row in m['chart_values']:
        if dig(metrics,row['pointer'].strip('/').split('/'))!=row['value']:raise ValueError('Chart value mismatch')
    from pypdf import PdfReader
    pages=PdfReader(out_dir/'poster_v2.pdf').pages
    if len(pages)!=3 or any([round(float(x)) for x in p.mediabox[2:]]!=[1152,720] for p in pages):raise ValueError('Expected three 16 x 10 in pages')
    print(f'PASS: three 16 x 10 in pages, {len(m["values"])} text values + {len(m["chart_values"])} chart values from run metrics, '
          f'{len(m["gates"])} gate claims, text >= {m["min_text_pt"]} pt and contrast >= {m["min_contrast"]}:1, '
          f'{m["page1_words"]} words on page 1. No model execution.')


def main():
    if '--check' in sys.argv:check_v2();return
    config=dict(stage='poster_v2_build',seed=None,source_runs=RUNS,output='poster/poster_v2.pdf')
    with Run(config,'Build poster v2 (dark, question-first) with backup pages',LEAD,sys.executable+' -m scripts.build_poster_v2',member=LEAD) as run:
        manifest=build_v2(ROOT/'poster');write_json(ROOT/'poster/poster_v2_manifest.json',manifest)
        run.metrics.update(values=len(manifest['values']),chart_values=len(manifest['chart_values']),gate_claims=len(manifest['gates']),
            page1_words=manifest['page1_words'],min_text_pt=manifest['min_text_pt'],outputs=manifest['outputs'],model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='JSON/Matplotlib',interpretation='Presentation of existing logged results; no new scientific result.',
            follow_ups='Present page 1 in Preview slideshow; arrow keys for backup pages 2-3. Check fit and readability on the MacBook.')
    check_v2();print('Build run:',run.run_id)


if __name__=='__main__':main()
