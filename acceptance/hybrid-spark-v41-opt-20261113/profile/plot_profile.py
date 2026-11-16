"""Plot measured stream elapsed time; kernel traces are reported separately."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text())
    colors = {'dspark':'#2865ac', 'before':'#b96628', 'graph':'#228673'}
    labels = {'dspark':'DSPARK (6 rows)', 'before':'Hybrid (16 rows)', 'graph':'Hybrid + proposal graph'}
    fig, axes = plt.subplots(1, 2, figsize=(12,5.4), gridspec_kw={'width_ratios':[1.2,1]})
    for variant in colors:
        bins = data['variants'][variant]['context_bins']
        axes[0].plot([b['prompt_tokens'][0]/1024 for b in bins],
                     [b['rank0_stages']['cycle']['median_ms'] for b in bins],
                     color=colors[variant], marker='o', markersize=4, label=labels[variant])
        axes[0].plot([b['prompt_tokens'][0]/1024 for b in bins],
                     [b['rank0_stages']['verify']['median_ms'] for b in bins],
                     color=colors[variant], linestyle='--', alpha=.8)
    axes[0].set(xlabel='Initial context (Ki tokens)', ylabel='Milliseconds / cycle',
                title='Median cycle (solid), verify (dashed)')
    axes[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5,-.17))
    stages = [('verify','#2e5d86','Verify'), ('draft','#94afc5','Draft'),
              ('hybrid_proposal','#d9a66b','Hybrid proposal'),
              ('accept','#cc7f5f','Accept'), ('hidden_commit','#6f9e87','Hidden commit'),
              ('rest','#d8dcdf','Other')]
    bottom = np.zeros(3)
    variants = list(colors)
    for stage, color, label in stages:
        values=[]
        for variant in variants:
            row = data['variants'][variant]['context_bins'][-1]
            s = row['rank0_stages']
            if stage == 'rest':
                used=sum(s[k]['mean_ms'] for k,_,_ in stages if k in s and k!='rest')
                value=max(0,s['cycle']['mean_ms']-used)
            else:
                value=s[stage]['mean_ms'] if stage in s else 0
            values.append(value)
        axes[1].bar(range(3),values,bottom=bottom,color=color,width=.64,label=label)
        bottom+=np.array(values)
    for i,variant in enumerate(variants):
        row=data['variants'][variant]['context_bins'][-1]
        axes[1].text(i,bottom[i]+.13,f"{100*row['rank0_mean_stage_fractions']['verify']:.1f}% verify",
                     ha='center',fontsize=9)
    axes[1].set(xticks=range(3),xticklabels=['DSPARK','Hybrid','Hybrid\nproposal graph'],
                ylabel='Milliseconds / cycle',title='64K stage breakdown (means)')
    axes[1].legend(fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.17))
    axes[1].set_ylim(0,max(bottom)*1.14)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.17)
        ax.set_axisbelow(True)
    fig.text(.5,.01,'One frozen DeNovoSWE prefix / bin, 16 event-timed cycles / rank. Stream elapsed includes waits and launch gaps.',
             ha='center',fontsize=8,color='#555555')
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(args.output,dpi=180)
    fig.savefig(args.output.with_suffix('.svg'))


if __name__ == '__main__':
    main()
