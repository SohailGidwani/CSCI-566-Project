"""Build poster v2: dark, question-first poster (page 1) plus four backup pages, 16 x 10 in each.

Wording: poster/poster_v2_text.yaml. Numbers are filled from logged run metrics, claims are checked against recorded
gates, and every text element must be >= 20 pt, inside the page and >= 4.5:1 contrast against its background.
Design: notes/poster-v2-design.md; revised November 26 per TA feedback (depth breakdown, two diagnostics). No model is loaded or executed.

python3 -m scripts.build_poster_v2           -> poster/poster_v2.pdf, poster/poster_v2_page{1..5}.png, manifest
python3 -m scripts.build_poster_v2 --check   -> verify outputs and sources against the manifest
"""
import json
from pathlib import Path
import re
import sys

from scripts.build_poster import ASSET_DPI,H,MIN_CONTRAST,MIN_PT,PREVIEW_DPI,W,Layout,contrast,dig,image,overlaps,pdf_page_sizes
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
    sequence='20261124-122911-08e5cf20',structured='20261118-202943-68fbf2ce',query='20261117-000350-f55e8602')
C=('conditions',)
SEL=('pools','selection')
VALUES={   # key -> (run alias, pointer, format)
    'c_depth_n':('graph',C+('parallel','final','validation_id','by_depth','1','examples'),'count'),
    'q_fixed':('query',('arms','fixed')+SEL+('unchanged_predictions',),'count'),
    'q_fixed_n':('query',('arms','fixed')+SEL+('examples',),'count'),
    'q_aug':('query',('arms','augmented')+SEL+('unchanged_predictions',),'count'),
    'q_aug_n':('query',('arms','augmented')+SEL+('examples',),'count'),
    's_s3_id':('sequence',C+('parallel','selected','selection','accuracy_by_loop',7),'pct'),
    's_lat_id':('sequence',C+('sequential','selected','selection','accuracy_by_loop',7),'pct'),
    's_s3_const':('sequence',C+('parallel','selected','selection','constant_accuracy'),'pct'),
    's_lat_const':('sequence',C+('sequential','selected','selection','constant_accuracy'),'pct'),
    'r_orig':('retrieval',('views','original','both_correct'),'count'),
    'r_orig_n':('retrieval',('views','original','families'),'count'),
    'r_names':('retrieval',('views','entity_names','both_correct'),'count'),
    'r_order':('retrieval',('views','edge_order','both_correct'),'count'),
    'r_q':('retrieval',('views','original','correct'),'count'),
    'r_qn':('retrieval',('views','original','examples'),'count'),
}
DEPTH_VALUES={   # key -> pointer into poster/depth/depth_037.json (built by scripts.depth_analysis from saved bank/traces)
    'd1_s3':('results','parallel','final','validation_id','1','correct'),
    'd1_lat':('results','sequential','final','validation_id','1','correct'),
    'd1_lat_base':('results','sequential','final','validation_id','1','baseline_correct'),
    'd1_n':('results','parallel','final','validation_id','1','examples'),
    'k_s3':('results','parallel','constant_class'),
    'k_lat':('results','sequential','constant_class'),
}
GATES=[('retrieval',('confirmation_gate_passed',),True),('graph',('candidate_gate_passed',),False),
    ('graph',('halting_head_trained',),False),('audit',('gate','all_depths_passed'),False),
    ('structured',('candidate_gate_passed',),True),
    ('sequence',('learning_gate_by_condition','parallel'),False),('sequence',('learning_gate_by_condition','sequential'),False)]
ASSETS=ROOT/'poster/overview'
DEPTH=ROOT/'poster/depth/depth_037.json'
DEPTHS=('1','2','3','4')
CONDS=(('parallel','S3',SKY),('sequential','Latin',ACCENT))
TRAIN_LINE='#C9C2B6'


def fmt(v,kind):
    if kind=='pct':return f'{v*100:.0f}%'
    if v!=round(v):raise ValueError('expected a count')
    return f'{round(v):,}'


def fill(spec,e,root=ROOT):
    from scripts.depth_analysis import check as depth_check
    depth_check(root,recompute=False)   # depth_037.json agrees with the logged per-depth counts and baselines
    depth=json.loads((root/'poster/depth/depth_037.json').read_text());values={}
    for key,(alias,path,kind) in VALUES.items():
        v=e.number('poster_v2',key,alias,path)
        values[key]=dict(text=fmt(v,kind),value=v,run=RUNS[alias],pointer='/'+'/'.join(map(str,path)))
    for key,path in DEPTH_VALUES.items():
        v=dig(depth,path);values[key]=dict(text=fmt(v,'count'),value=v,file='poster/depth/depth_037.json',pointer='/'+'/'.join(path))
    for alias,path,expected in GATES:
        if dig(e.read(alias),path) is not expected:raise ValueError(f'Poster claim does not match recorded gate: {alias} {path}')
    g=e.read('graph')
    if len({dig(g,C+(c,r,'validation_id','by_depth',d,'examples')) for c in ('parallel','sequential') for r in ('selected','final') for d in DEPTHS})!=1:
        raise ValueError('Caption assumes the same number of held-out graphs at every depth')
    for view,d in e.read('retrieval')['views'].items():   # "Already correct after one loop", every view
        if d['correct_by_loop'][0]!=d['examples']:raise ValueError(f'034 {view} not fully correct at loop 1')
    if e.read('query')['arms']['fixed'][SEL[0]][SEL[1]]['both_correct']!=0:raise ValueError('026 query swap no longer shows zero both-correct pairs')
    config=yaml.safe_load((root/f'runs/{RUNS["structured"]}/config.yaml').read_text())['data']
    if (config['train_depths'],config['validation_depths'])!=([1],[1]):raise ValueError('033 is described as depth-one only')
    text=json.dumps(spec,ensure_ascii=False)
    used=set(re.findall(r'\{\{(\w+)\}\}',text))
    if used!=set(values):raise ValueError(f'Placeholder mismatch: {sorted(used^set(values))}')
    return json.loads(re.sub(r'\{\{(\w+)\}\}',lambda m:values[m.group(1)]['text'],text)),values,depth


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


def depth_panels(fig,box,e,depth,chart,roles=('final',),star=None,legend=False,direct_labels=False):
    """Run 037 accuracy by path depth, one panel per rule. Accuracies are bound to the logged per-depth counts
    (same values depth_analysis recomputed from saved predictions); the per-depth constant baseline comes from depth_037.json."""
    x,y,w,h=box;gap=.55;pw=(w-gap)/2;axs=[]
    for i,(cond,label,color) in enumerate(CONDS):
        ax=fig.add_axes([(x+i*(pw+gap))/W,1-(y+h)/H,pw/W,h/H]);ax.set_facecolor(BG);axs.append(ax)
        ds=[int(d) for d in DEPTHS]
        for role in roles:
            style='-' if role=='final' else '--'
            for split,c in (('train',TRAIN_LINE),('validation_id',SKY)):
                acc=[100*e.accuracy(chart,f'{cond} {role} {split} depth {d}','graph',C+(cond,role,split,'by_depth',d,'loops','8','accuracy'),
                    C+(cond,role,split,'by_depth',d,'loops','8','correct'),C+(cond,role,split,'by_depth',d,'examples')) for d in DEPTHS]
                ax.plot(ds,acc,style,color=c,lw=3,marker='o',ms=8,label=f'{"training" if split=="train" else "new graphs"}{"" if len(roles)==1 else ", "+role}')
        base=[100*depth['results'][cond]['final']['validation_id'][d]['baseline'] for d in DEPTHS]
        ax.plot(ds,base,linestyle=(0,(2,2)),color=ACCENT,lw=3,marker='s',ms=7,label='constant class')
        if star is not None:
            ax.scatter([.72],[100*star],marker='*',s=520,color=CREAM,zorder=5,label='separate depth-one model')
        ax.set_xlim(.5 if star is not None else .7,4.3);ax.set_ylim(0,108);ax.set_xticks(ds,[str(d) for d in ds])
        ax.set_yticks([0,50,100]);ax.tick_params(colors=MUTED,labelsize=20,length=0,pad=6)
        if i:ax.set_yticklabels([])
        for t in ax.get_xticklabels()+ax.get_yticklabels():t.set_color(SOFT if t in ax.get_xticklabels() else MUTED);t.set_family(SANS)
        ax.grid(axis='y',color='#34322E',lw=1);ax.set_axisbelow(True)
        for side in ('top','right'):ax.spines[side].set_visible(False)
        for side in ('left','bottom'):ax.spines[side].set_color(BAR_EDGE)
        ax.set_title(label,loc='left',fontsize=22,fontweight='bold',color=CREAM,family=SANS,pad=8)   # neutral: blue/orange already mean series
        if direct_labels and i==0:   # name the lines in place instead of a legend
            ax.text(2.5,84,'training',fontsize=20,color=TRAIN_LINE,family=SANS,ha='center',va='top')
            ax.text(2.5,38,'new graphs',fontsize=20,color=SKY,family=SANS,ha='center',va='bottom')
        ax.set_xlabel('path depth',fontsize=20,color=MUTED,family=SANS,labelpad=4)
    if legend:
        handles,labels=axs[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(x/W,1-(y+h+.85)/H),ncol=3,frameon=False,fontsize=20,labelcolor=SOFT,handlelength=2.2)
    return axs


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


def page1(s,e,depth):
    fig,lay=page()
    lay.block('byline',[[{'muted':s['byline']}]],box=(.6,.5,14.8,.42),size=20,single=True)
    lay.block('question',[[{'title':s['question']}]],box=(.6,1.15,6.9,3.6),size=56,family=SERIF,leading=1.08)
    loops(axes(fig,.6,4.85,6.8,1.55))
    lay.block('lede',s['lede'],box=(.6,6.75,6.9,1.35),size=22)
    lay.block('task_line',s['task_line'],box=(.6,8.2,6.9,1.4),size=20)
    lay.block('did',[[{'italic':s['did']}]],box=(8.1,1.15,7.3,.75),size=40,family=SERIF,single=True)
    lay.block('answer',[[{'bold':s['answer']}]],box=(8.1,2.0,7.3,.95),size=26)
    depth_panels(fig,(8.65,3.5,6.75,1.6),e,depth,'page1',direct_labels=True)
    lay.block('caption',s['caption'],box=(8.1,6.08,7.3,1.05),size=20,color=MUTED)
    lay.block('why',s['why'],box=(8.1,7.15,7.3,1.6),size=22,gap=.08)
    lay.block('end',[[{'bold':s['end']}]],box=(8.1,8.85,7.3,.85),size=24)
    overlaps([(*b['box'],b['name']) for b in lay.placed]+[(.6,4.85,6.8,1.55,'loops'),(8.1,3.0,7.3,3.0,'chart')])
    return fig,lay


def page2(s):
    fig,lay=page()
    lay.block('task_heading',[[{'title':s['task_heading']}]],box=(.6,.6,14.8,.75),size=40,family=SERIF,single=True)
    imgs=[panel(fig,'operator_example',.6,1.6),panel(fig,'model_sketch',6.95,1.6)]
    lay.block('task_facts',s['task_facts'],box=(6.95,4.75,8.45,4.75),size=22,gap=.14)
    lay.block('task_note',s['task_note'],box=(.6,6.4,5.85,1.1),size=20)
    lay.block('task_plan',s['task_plan'],box=(.6,7.65,5.85,1.85),size=22)
    overlaps([(*b['box'],b['name']) for b in lay.placed]+[(i['x'],i['y'],i['w'],i['h'],i['name']) for i in imgs])
    return fig,lay,imgs


def page3(s,e,depth):
    fig,lay=page()
    lay.block('depth_heading',[[{'title':s['depth_heading']}]],box=(.6,.6,14.8,.75),size=40,family=SERIF,single=True)
    star=depth['depth_one_only_model']['accuracy']
    depth_panels(fig,(1.25,1.95,14.15,3.35),e,depth,'page3',roles=('selected','final'),star=star,legend=True)
    lay.block('depth_note',s['depth_note'],box=(.6,7.45,14.8,2.15),size=22,gap=.12)
    overlaps([(*b['box'],b['name']) for b in lay.placed]+[(.6,1.4,14.8,5.95,'chart')])
    return fig,lay


def page4(s):
    fig,lay=page()
    lay.block('diag_heading',[[{'title':s['diag_heading']}]],box=(.6,.6,14.8,.75),size=40,family=SERIF,single=True)
    for side,x,w in (('qs',.6,6.9),('op',8.1,7.3)):
        lay.block(f'{side}_label',s[f'{side}_label'],box=(x,1.75,w,.5),size=24,single=True)
        lay.block(f'{side}_number',[[{'accent':s[f'{side}_number']}]],box=(x,2.4,w,1.5),size=88,family=SERIF,single=True,leading=1.0)
        lay.block(f'{side}_body',s[f'{side}_body'],box=(x,4.15,w,4.9),size=24,gap=.2)
    overlaps([(*b['box'],b['name']) for b in lay.placed])
    return fig,lay


def page5(s):
    fig,lay=page()
    lay.block('win_heading',[[{'title':s['win_heading']}]],box=(.6,.6,14.8,.75),size=40,family=SERIF,single=True)
    lay.block('win_number',[[{'accent':s['win_number']}]],box=(.6,1.6,14.8,1.9),size=120,family=SERIF,single=True,leading=1.0)
    lay.block('win_body',s['win_body'],box=(.6,3.75,12.5,3.1),size=26,gap=.18)
    lay.block('win_caveat',s['win_caveat'],box=(.6,7.2,13.0,2.1),size=22)
    overlaps([(*b['box'],b['name']) for b in lay.placed])
    return fig,lay


def build_v2(out_dir,e=None,root=ROOT):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True);e=e or Evidence(root,RUNS)
    spec,values,depth=fill(yaml.safe_load((root/'poster/poster_v2_text.yaml').read_text()),e,root)
    with plt.rc_context({'pdf.fonttype':42}):
        f1,l1=page1(spec,e,depth);f2,l2,imgs=page2(spec);f3,l3=page3(spec,e,depth);f4,l4=page4(spec);f5,l5=page5(spec)
        pages=[('page1',f1,l1),('page2',f2,l2),('page3',f3,l3),('page4',f4,l4),('page5',f5,l5)]
        smallest=min(audit_text(f,n) for n,f,_ in pages)
        with PdfPages(out_dir/'poster_v2.pdf',metadata={'Title':'Can a neural network learn how long to think?'}) as pdf:
            for n,f,_ in pages:
                pdf.savefig(f,facecolor=BG);f.savefig(out_dir/f'poster_v2_{n}.png',dpi=PREVIEW_DPI,facecolor=BG);plt.close(f)
        visible(out_dir/'poster_v2_page2.png',imgs)
    def count(p):return len(re.sub(r'\{.*?\}','',' '.join(t if isinstance(t,str) else next(iter(t.values())) for t in p)).split())
    words=sum(count(p) for k in ('lede','task_line','caption','why') for p in spec[k])+sum(len(spec[k].split()) for k in ('question','did','answer','end'))
    outputs=['poster_v2.pdf']+[f'poster_v2_{n}.png' for n,_,_ in pages]
    return dict(values=values,gates=[dict(run=RUNS[a],pointer='/'+'/'.join(p),expected=x) for a,p,x in GATES],
        chart_values=[dict(chart=r['figure'],pointer=r['pointer'],value=r['value']) for r in e.records if r['figure'] in ('page1','page3')],
        depth_file_sha256=sha(root/'poster/depth/depth_037.json'),
        text_blocks={n:l.placed for n,_,l in pages},images=imgs,page1_words=words,min_text_pt=smallest,
        min_contrast=MIN_CONTRAST,page_inches=[W,H],pages=len(pages),source_files=e.sources,
        spec_sha256=sha(root/'poster/poster_v2_text.yaml'),builder_sha256=sha(__file__),
        layout_sha256=sha(root/'scripts/build_poster.py'),outputs={n:sha(out_dir/n) for n in outputs},model_executions=0)


def check_v2(root=ROOT,out_dir=None):
    root=Path(root);out_dir=Path(out_dir or root/'poster');m=json.loads((out_dir/'poster_v2_manifest.json').read_text())
    if sha(Path(__file__))!=m['builder_sha256'] or sha(root/'scripts/build_poster.py')!=m['layout_sha256']:raise ValueError('Builder changed since export')
    if sha(root/'poster/poster_v2_text.yaml')!=m['spec_sha256']:raise ValueError('Poster wording changed since export; rebuild')
    if sha(root/'poster/depth/depth_037.json')!=m['depth_file_sha256']:raise ValueError('Depth analysis changed since export; rebuild')
    for rel,v in m['source_files'].items():
        if sha(root/rel)!=v:raise ValueError(f'Source changed: {rel}')
    for img in m['images']:
        if sha(ASSETS/f'{img["name"]}.png')!=img['sha256']:raise ValueError(f'Asset changed: {img["name"]}')
    for n,v in m['outputs'].items():
        if sha(out_dir/n)!=v:raise ValueError(f'Output changed: {n}')
    depth=json.loads((root/'poster/depth/depth_037.json').read_text())
    for key,v in m['values'].items():
        src=depth if 'file' in v else json.loads((root/f'runs/{v["run"]}/metrics.json').read_text())
        if dig(src,v['pointer'].strip('/').split('/'))!=v['value']:raise ValueError(f'Value mismatch: {key}')
    metrics=json.loads((root/f'runs/{RUNS["graph"]}/metrics.json').read_text())
    for row in m['chart_values']:
        if dig(metrics,row['pointer'].strip('/').split('/'))!=row['value']:raise ValueError('Chart value mismatch')
    if pdf_page_sizes(out_dir/'poster_v2.pdf')!=[(1152.0,720.0)]*m['pages']:raise ValueError('Expected 16 x 10 in pages')
    print(f'PASS: {m["pages"]} pages of 16 x 10 in, {len(m["values"])} text values + {len(m["chart_values"])} chart values from records, '
          f'{len(m["gates"])} gate claims, text >= {m["min_text_pt"]} pt and contrast >= {m["min_contrast"]}:1, '
          f'{m["page1_words"]} words on page 1. No model execution.')


def main():
    if '--check' in sys.argv:check_v2();return
    config=dict(stage='poster_v2_build',seed=None,source_runs=RUNS,output='poster/poster_v2.pdf')
    with Run(config,'Build poster v2 (dark, question-first) with backup pages; TA-feedback revision',LEAD,sys.executable+' -m scripts.build_poster_v2',member=LEAD) as run:
        manifest=build_v2(ROOT/'poster');write_json(ROOT/'poster/poster_v2_manifest.json',manifest)
        run.metrics.update(values=len(manifest['values']),chart_values=len(manifest['chart_values']),gate_claims=len(manifest['gates']),
            page1_words=manifest['page1_words'],min_text_pt=manifest['min_text_pt'],outputs=manifest['outputs'],model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='JSON/Matplotlib',interpretation='Presentation of existing logged results and the saved-file depth analysis; no new scientific result.',
            follow_ups='Present page 1 in Preview slideshow; arrow keys for backup pages 2-5. Teammate review pending.')
    check_v2();print('Build run:',run.run_id)


if __name__=='__main__':main()
