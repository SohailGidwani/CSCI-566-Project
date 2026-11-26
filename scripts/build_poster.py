"""Build the one-page digital poster (16 x 10 in) from poster/poster_text.yaml and poster/overview assets.

Numbers are filled from logged run metrics; claims are checked against recorded gates; assets are placed at 100%.
No model is loaded or executed.

python3 -m scripts.build_poster           -> poster/poster.pdf, poster/poster_preview.png, poster/poster_manifest.json
python3 -m scripts.build_poster --check   -> verify outputs and sources against the manifest
"""
import json
import math
from pathlib import Path
import re
import sys

from scripts.final_figures import BLUE,GRAY,INK,ORANGE,Evidence,sha
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
import numpy as np
from PIL import Image
import yaml

from src.runtime import ROOT,LEAD,Run,write_json

W,H=16.0,10.0
MIN_PT=20
ASSET_DPI=250
PREVIEW_DPI=189   # 3024 px across 16 in: the 14-inch MacBook Pro's native width
RUNS=dict(retrieval='20261118-210158-b3642ee4',audit='20261119-121842-6ff8f7dd',graph='20261120-121102-80d334cb',
    sequence='20261124-122911-08e5cf20')
C=('conditions',)
VALUES={
    'c_train_n':('graph',C+('parallel','final','train','examples')),
    'c_id_n':('graph',C+('parallel','final','validation_id','examples')),
    'c_sel_step':('graph',C+('parallel','selected_step')),
    'c_final_step':('graph',C+('parallel','final','step')),
    'r_orig':('retrieval',('views','original','both_correct')),
    'r_orig_n':('retrieval',('views','original','families')),
}
GATES=[('retrieval',('confirmation_gate_passed',),True),('graph',('candidate_gate_passed',),False),
    ('graph',('halting_head_trained',),False),('audit',('gate','all_depths_passed'),False),
    ('sequence',('learning_gate_by_condition','parallel'),False),('sequence',('learning_gate_by_condition','sequential'),False)]
# The caption states one selected/final step for both operators and one sample size: require that to be true.
SAME=[(C+('parallel','selected_step'),C+('sequential','selected_step')),(C+('parallel','final','step'),C+('sequential','final','step')),
    (C+('parallel','final','train','examples'),C+('sequential','final','train','examples')),
    (C+('parallel','final','validation_id','examples'),C+('sequential','final','validation_id','examples'))]

# Layout in inches from the top-left corner (see notes/poster-plan.md). Images are placed at their native size.
TEXT={'title':dict(box=(.35,.24,15.3,.8),size=42,family='DejaVu Serif',single=True),
      'subtitle':dict(box=(.35,1.06,15.3,.4),size=20,color=GRAY,single=True),
      'question':dict(box=(.35,1.5,5.5,1.6),size=22),
      'headline':dict(box=(6.25,1.5,9.4,.45),size=26),
      'caption':dict(box=(6.25,6.33,9.4,1.04),size=20,color=GRAY),
      'takeaway':dict(box=(8.75,7.62,6.9,2.15),size=22,gap=.2)}
IMAGES={'operator_example':(.35,3.15),'overview_graph_result':(6.25,1.98),'model_sketch':(.35,7.4)}
RULE_Y=7.42
STYLES={'plain':dict(color=INK),'bold':dict(color=INK,weight='bold'),'gray':dict(color=GRAY),
    's3':dict(color=BLUE,weight='bold'),'latin':dict(color=ORANGE,weight='bold')}


def dig(x,path):
    for part in path:x=x[int(part)] if isinstance(x,list) else x[part]
    return x


def fill(spec,e):
    values={}
    for key,(alias,path) in VALUES.items():
        v=e.number('poster',key,alias,path)
        if v!=round(v):raise ValueError(f'{key} should be a count')
        values[key]=dict(text=f'{round(v):,}',value=v,run=RUNS[alias],pointer='/'+'/'.join(map(str,path)))
    for alias,path,expected in GATES:
        if dig(e.read(alias),path) is not expected:raise ValueError(f'Poster claim does not match recorded gate: {alias} {path}')
    for a,b in SAME:
        if dig(e.read('graph'),a)!=dig(e.read('graph'),b):raise ValueError(f'Caption assumes {a} == {b}')
    text=json.dumps(spec,ensure_ascii=False)
    used=set(re.findall(r'\{\{(\w+)\}\}',text))
    if used!=set(values):raise ValueError(f'Placeholder mismatch: {sorted(used^set(values))}')
    return json.loads(re.sub(r'\{\{(\w+)\}\}',lambda m:values[m.group(1)]['text'],text)),values


def contrast(fg,bg):
    """WCAG 2 contrast ratio between two hex colors."""
    def lum(h):
        c=[int(h.lstrip('#')[i:i+2],16)/255 for i in (0,2,4)]
        c=[x/12.92 if x<=.03928 else ((x+.055)/1.055)**2.4 for x in c]
        return .2126*c[0]+.7152*c[1]+.0722*c[2]
    a,b=sorted((lum(fg),lum(bg)),reverse=True);return (a+.05)/(b+.05)


MIN_CONTRAST=4.5
_TEXT_TO_PATH=TextToPath()
# Wrap at 97% of each box: Linux CI (newer Matplotlib) measures text slightly wider than macOS.
WRAP_SLACK=.03


def pdf_page_sizes(path):
    """[(width_pt, height_pt), ...] per page, read from the PDF's MediaBox entries (no extra dependency)."""
    data=Path(path).read_bytes()
    return [(float(w),float(h)) for w,h in re.findall(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]',data)]


def words(paragraph,styles=STYLES):
    """A paragraph (list of runs) -> words, each a list of (text, style) segments; runs may join inside a word."""
    out=[[]]
    for run in paragraph:
        style,text=('plain',run) if isinstance(run,str) else next(iter(run.items()))
        if style not in styles:raise ValueError(f'Unknown style {style}')
        for i,part in enumerate(text.split(' ')):
            if i:out.append([])
            if part:out[-1].append((part,style))
    return [w for w in out if w]


class Layout:
    def __init__(self,fig,styles=STYLES,bg='#FFFFFF'):
        self.fig=fig;self.r=fig.canvas.get_renderer();self.placed=[];self.styles=styles;self.bg=bg

    def width(self,text,size,family,style):
        """Inches, from the font's unhinted advances: identical on every platform and DPI (renderer extents are
        pixel-snapped by FreeType hinting, which differs between macOS and Linux and broke CI line breaks)."""
        st=self.styles[style]
        prop=FontProperties(family=family,size=size,weight=st.get('weight','normal'),style=st.get('style','normal'))
        return _TEXT_TO_PATH.get_text_width_height_descent(text,prop,ismath=False)[0]/72

    def block(self,name,paragraphs,box,size,family='DejaVu Sans',color=None,single=False,gap=.1,leading=1.22):
        if size<MIN_PT:raise ValueError(f'{name}: {size} pt is below the {MIN_PT} pt minimum')
        x0,y0,bw,bh=box;line_h=size*leading/72;space=self.width('a a',size,family,'plain')-self.width('aa',size,family,'plain')
        y=y0;lines_total=0
        for p_i,paragraph in enumerate(paragraphs):
            if p_i:y+=gap
            lines=[[]];cur=0
            for word in words(paragraph,self.styles):
                ww=sum(self.width(t,size,family,s) for t,s in word)
                if lines[-1] and cur+space+ww>bw*(1-WRAP_SLACK):
                    if single:raise ValueError(f'{name} must fit on one line')
                    lines.append([]);cur=0
                cur+=(space if lines[-1] else 0)+ww;lines[-1].append(word)
                if ww>bw*(1-WRAP_SLACK):raise ValueError(f'{name}: a word is wider than its box')
            for line in lines:
                x=x0
                for k,word in enumerate(line):
                    if k:x+=space
                    for t,s in word:
                        st=self.styles[s];c=color if (color and s=='plain') else st['color']
                        if contrast(c,self.bg)<MIN_CONTRAST:raise ValueError(f'{name}: text color {c} has contrast {contrast(c,self.bg):.2f} < {MIN_CONTRAST} on {self.bg}')
                        self.fig.text(x/W,1-y/H,t,fontsize=size,family=family,fontweight=st.get('weight','normal'),fontstyle=st.get('style','normal'),color=c,va='top',ha='left')
                        x+=self.width(t,size,family,s)
                y+=line_h;lines_total+=1
        used=y-y0
        if used>bh:raise ValueError(f'{name} overflows its box: needs {used:.2f} in, has {bh:.2f} in')
        self.placed.append(dict(name=name,box=box,size=size,lines=lines_total,used_in=round(used,3)))


def ink_left(path):
    """Inches of white space before the first non-white pixel column, so content (not the image box) aligns."""
    with Image.open(path) as im:
        gray=np.asarray(im.convert('L'))
    cols=np.where((gray<245).any(axis=0))[0]
    return cols[0]/ASSET_DPI


def image(fig,name,x,y,assets):
    path=assets/f'{name}.png'
    with Image.open(path) as im:
        px=im.size;arr=plt.imread(path)
    w,h=px[0]/ASSET_DPI,px[1]/ASSET_DPI
    pad=ink_left(path);x-=pad   # x names where the ink starts: the column's text edge
    if x<0 or y<0 or x+w>W+1e-6 or y+h>H+1e-6:raise ValueError(f'{name} falls off the page')
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H]);ax.imshow(arr,interpolation='none');ax.axis('off')
    return dict(name=name,x=round(x,4),y=y,w=w,h=h,ink_left_in=round(pad,4),scale=1.0,sha256=sha(path))


def overlaps(rects):
    for i,a in enumerate(rects):
        for b in rects[i+1:]:
            if a[0]<b[0]+b[2]-1e-6 and b[0]<a[0]+a[2]-1e-6 and a[1]<b[1]+b[3]-1e-6 and b[1]<a[1]+a[3]-1e-6:
                raise ValueError(f'Layout overlap: {a[4]} and {b[4]}')


def build(out_dir,e=None,root=ROOT):
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True);e=e or Evidence(root,RUNS)
    spec,values=fill(yaml.safe_load((root/'poster/poster_text.yaml').read_text()),e)
    fig=plt.figure(figsize=(W,H));fig.patch.set_facecolor('white')
    with plt.rc_context({'pdf.fonttype':42}):
        lay=Layout(fig)
        lay.block('title',[[spec['title']]],**TEXT['title']);lay.block('subtitle',[[spec['subtitle']]],**TEXT['subtitle'])
        for name in ('question','headline','caption','takeaway'):lay.block(name,spec[name],**TEXT[name])
        imgs=[image(fig,n,x,y,root/'poster/overview') for n,(x,y) in IMAGES.items()]
        fig.add_artist(plt.Line2D([.35/W,15.65/W],[1-RULE_Y/H]*2,color='#C9CDD1',linewidth=1))
        overlaps([(*v['box'],k) for k,v in TEXT.items()]+[(i['x'],i['y'],i['w'],i['h'],i['name']) for i in imgs])
        fig.savefig(out_dir/'poster.pdf',facecolor='white')
        fig.savefig(out_dir/'poster_preview.png',dpi=PREVIEW_DPI,facecolor='white')
    plt.close(fig)
    body=sum(len(' '.join(t if isinstance(t,str) else next(iter(t.values())) for t in p).split()) for k in ('question','headline','caption','takeaway') for p in spec[k])
    return dict(values=values,gates=[dict(run=RUNS[a],pointer='/'+'/'.join(p),expected=x) for a,p,x in GATES],
        text_blocks=lay.placed,images=imgs,body_words=body,page_inches=[W,H],min_text_pt=min(p['size'] for p in lay.placed),
        source_files=e.sources,spec_sha256=sha(root/'poster/poster_text.yaml'),builder_sha256=sha(__file__),
        outputs={n:sha(out_dir/n) for n in ('poster.pdf','poster_preview.png')},model_executions=0)


def check(root=ROOT,out_dir=None):
    root=Path(root);out_dir=Path(out_dir or root/'poster');m=json.loads((out_dir/'poster_manifest.json').read_text())
    if sha(Path(__file__))!=m['builder_sha256']:raise ValueError('Builder changed since export')
    if sha(root/'poster/poster_text.yaml')!=m['spec_sha256']:raise ValueError('Poster wording changed since export; rebuild')
    for rel,v in m['source_files'].items():
        if sha(root/rel)!=v:raise ValueError(f'Source changed: {rel}')
    for img in m['images']:
        if sha(root/'poster/overview'/f'{img["name"]}.png')!=img['sha256']:raise ValueError(f'Asset changed: {img["name"]}')
    for n,v in m['outputs'].items():
        if sha(out_dir/n)!=v:raise ValueError(f'Output changed: {n}')
    for key,v in m['values'].items():
        if dig(json.loads((root/f'runs/{v["run"]}/metrics.json').read_text()),v['pointer'].strip('/').split('/'))!=v['value']:raise ValueError(f'Value mismatch: {key}')
    if pdf_page_sizes(out_dir/'poster.pdf')!=[(1152.0,720.0)]:raise ValueError('Poster must be one 16 x 10 in page')
    print(f'PASS: one 16 x 10 in page, {len(m["values"])} source-bound values, {len(m["gates"])} gate claims, '
          f'{len(m["images"])} assets at 100%, text >= {m["min_text_pt"]} pt, {m["body_words"]} body words. No model execution.')


def main():
    if '--check' in sys.argv:check();return
    config=dict(stage='poster_build',seed=None,source_runs=RUNS,output='poster/poster.pdf')
    with Run(config,'Build one-page digital poster',LEAD,sys.executable+' -m scripts.build_poster',member=LEAD) as run:
        manifest=build(ROOT/'poster');write_json(ROOT/'poster/poster_manifest.json',manifest)
        run.metrics.update(values=len(manifest['values']),gate_claims=len(manifest['gates']),body_words=manifest['body_words'],
            min_text_pt=manifest['min_text_pt'],outputs=manifest['outputs'],model_executions=0,new_model_predictions=0)
        run.record.update(device='cpu',dtype='JSON/Matplotlib',interpretation='Presentation of existing logged results; no new scientific result.',
            follow_ups='Open poster/poster.pdf in Preview slideshow on the 14-inch MacBook Pro; check fit and group readability.')
    check();print('Build run:',run.run_id)


if __name__=='__main__':main()
