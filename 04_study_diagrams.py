"""Draw the two study figures as 15 cm vector PDFs. Run with Python and Matplotlib."""

from pathlib import Path

import matplotlib as mpl
mpl.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

# All displayed text is kept here for translation.
TEXT = {
    'overview': 'Forecasting six-month valuation changes',
    'equation': r'$Y=\log(V_h/V_t)$',
    'sources': ['Transfermarkt (TM)', 'FIFA / EA FC', 'StatsBomb'],
    'source_notes': ['Enriched player histories', 'Player attributes', 'Match events'],
    'card_labels': ['OVR', 'POT'],
    'cohort': 'Link players at the same half-year end',
    'strata': 'Forecast on 30 June and 31 December. Fit outfield players and goalkeepers separately.',
    'variants': ['Common profile', 'TM + FIFA', 'TM + StatsBomb', 'All three sources'],
    'fit': r'GAM $\cdot$ CatBoost $\cdot$ Random forest $\cdot$ MLP',
    'selection': 'Compare full and LASSO-selected tabular inputs within each model.',
    'sequence': 'Optional recurrent branches encode individual matches and daily readership.',
    'origin': 'Forecast origin', 'observed': 'Six months later',
    'starting_value': r'$V_t$', 'endpoint_value': r'$V_h$',
    'model': 'Fitted model', 'persistence': 'Persistence',
    'model_value': r'$\widehat V_h=V_t\exp(\widehat Y)$', 'unchanged': r'$\widehat V_h=V_t$',
    'compare': 'Compare both forecasts', 'against': 'with the observed value',
    'timeline': ['Train', 'Validate', 'Test'],
    'dates': ['Through Dec 2023', 'Jun and Dec 2024', 'Jun and Dec 2025'],
    'preprocessing': 'Linking players and separating features from outcomes',
    'linked_sources': ['Transfermarkt', 'FIFA / EA FC', 'StatsBomb'],
    'identifiers': ['Reference player ID', 'Alias and birth date', 'Alias and club-season roster'],
    'linked': 'One linked player at a half-year end',
    'eligible': 'Unambiguous IDs and at least one recorded appearance in the half-year',
    'predictors': 'Predictors', 'outcome': 'Outcome',
    'x': r'$X(t)$', 'y': r'$Y$', 'at_t': r'available by $t$', 'at_h': r'observed at $h$',
    'tags': ['TM', 'EA', 'SB', 'SB'],
    'histories': ['Starting value and prior history', 'Latest rating, at most 365 days old',
                  'Event aggregates from the prior 180 days', 'Ordered matches in the calendar half-year'],
    'carry': ['At either endpoint, carry forward the', 'last positive valuation if no new', 'valid amount was published.'],
    'validation_title': 'Chronological model fitting and evaluation',
    'fit_labels': ['Train through 2023', 'Validate in 2024', 'Test in 2025'],
    'fit_actions': ['Fit transforms and model', 'Tune hyperparameters', 'Score held-out forecasts'],
    'selection_note': 'In the reduced-input analysis, fit the LASSO selector on training data.',
    'availability': 'Training outcomes must be observable when the model is fitted.',
}

DARK = '#182C43'
TEAL = '#15559B'
LEAF = '#B84B00'
MID = '#435466'
RULE = '#9EAFBC'
PALE = '#EAF3FB'
WARM = '#FFF2E5'
AMBER = '#00756E'
GOLD = '#FFD096'
WIDTH = 150
HERE = Path(__file__).resolve().parent
mpl.rcParams.update({'text.usetex':True, 'font.family':'serif', 'font.size':8,
                     'mathtext.fontset':'stix', 'pdf.fonttype':42, 'ps.fonttype':42})


def page(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0), aspect='equal')
    ax.axis('off')
    return fig, ax


def text(ax, x, y, label, size=8.4, color=DARK, weight='normal', align='left', serif=False):
    return ax.text(x, y, label, fontsize=size*.89, color=color, weight=weight, ha=align, va='center',
                   family='serif', clip_on=False)


def line(ax, p1, p2, color=RULE, width=.65):
    ax.plot([p1[0],p2[0]], [p1[1],p2[1]], lw=width, color=color, solid_capstyle='round')


def rect(ax, x, y, w, h, fill, edge='none', lw=.65):
    ax.add_patch(Rectangle((x,y), w, h, facecolor=fill, edgecolor=edge, lw=lw))


def dot(ax, x, y, r, fill, edge='none', lw=.65):
    ax.add_patch(Circle((x,y), r, facecolor=fill, edgecolor=edge, lw=lw))


def arrow(ax, p1, p2, color, width=.85, size=7):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=size, lw=width,
                                 color=color, shrinkA=0, shrinkB=0))


def source_vignettes(ax, centers, colors):
    """Three schematic marks, without numerical scores, coordinates or valuation amounts."""
    x, y = centers[0], 28.5
    c = colors[0]
    line(ax,(x-12.5,y+5.6),(x+13,y+5.6),'#648381',.5)
    line(ax,(x-12.5,y+5.6),(x-12.5,y-6.1),'#648381',.5)
    path = [(x-11.6,y+3.1),(x-6.5,y+3.1),(x-6.5,y-.3),(x-1.5,y-.3),
            (x-1.5,y-3.6),(x+4.4,y-3.6),(x+4.4,y-1.7),(x+9.6,y-1.7)]
    ax.plot(*zip(*path), color=c, lw=1.65, solid_capstyle='butt', solid_joinstyle='miter')
    dot(ax,*path[-1],1.15,c)

    x = centers[1]
    c = colors[1]
    # A profile card shows the names of two actual EA attributes without assigning ratings.
    rect(ax,x-10.7,y-5.7,20.1,11.2,'none','#648381',.68)
    rect(ax,x-9.2,y-6.8,20.1,11.2,DARK,c,.83)
    dot(ax,x-4.1,y-3.0,1.37,'none',c,.84)
    ax.add_patch(Arc((x-4.1,y+2.1),6.25,4.8,theta1=186,theta2=354,edgecolor=c,lw=.85))
    line(ax,(x-0.2,y-5.1),(x-0.2,y+2.8),'#648381',.56)
    text(ax,x+1.0,y-3.5,TEXT['card_labels'][0],6.0,c,'bold')
    text(ax,x+1.0,y+.2,TEXT['card_labels'][1],6.0,c,'bold')

    x = centers[2]
    c = colors[2]
    rect(ax,x-12.6,y-6.0,25.2,12.6,'none','#9eadaa',.64)
    line(ax,(x-.35,y-6),(x-.35,y+6.6),'#718e8b',.53)
    dot(ax,x-.35,y+.3,2.15,'none','#718e8b',.48)
    rect(ax,x+9.1,y-3.0,3.5,6.5,'none','#95aaa6',.6)
    path=[(x-9.6,y+3.7),(x-4.6,y-1.9),(x+.7,y+2.8),(x+8.4,y-1.0)]
    for a,b in zip(path[:-1],path[1:]):
        line(ax,a,b,c,1.03)
    for a in path[:-1]:
        dot(ax,*a,.76,c)
    arrow(ax,path[-2],path[-1],c,1.04,6.8)


def overview(marked=False):
    from matplotlib.path import Path as VectorPath
    from matplotlib.patches import PathPatch

    def curve(points, color, lw):
        geometry = VectorPath(points, [VectorPath.MOVETO] + [VectorPath.CURVE4]*3)
        ax.add_patch(PathPatch(geometry, edgecolor=color, facecolor='none', lw=lw, capstyle='round'))

    fig, ax = page(132)
    text(ax,3.5,5.8,TEXT['overview'],15.2,serif=True)
    dark_bg = DARK
    light_inks = ['#89CCFF','#FFB875','#79DED2']
    source_inks = ['#15559B','#B84B00','#00756E']
    centers = [27.2,75,122.8]
    rect(ax,3.5,12,143,32.0,dark_bg)
    source_vignettes(ax,centers,light_inks)
    for x,source,note,col in zip(centers,TEXT['sources'],TEXT['source_notes'],light_inks):
        text(ax,x,17.2,source,10,'white','bold','center')
        text(ax,x,39.3,note,7.85,col,align='center')
    for i in (0,2):
        x=centers[i]
        curve([(x,44),(x,48.9),(75,42.9),(75,49.1)],source_inks[i],.94)
    line(ax,(75,44),(75,49.1),source_inks[1],.94)
    dot(ax,75,49.1,.85,DARK)
    text(ax,75,53.4,TEXT['cohort'],12.2,weight='bold',align='center')
    text(ax,75,58.6,TEXT['strata'],7.8,MID,align='center')

    # Each source set has the same explicit label and source-colour segments for greyscale use.
    groups = [(0,), (0,1), (0,2), (0,1,2)]
    positions = [19,55,91,131]
    for x,label,group in zip(positions,TEXT['variants'],groups):
        start = x - (len(group)*5.0+(len(group)-1)*.65)/2
        for j,src in enumerate(group):
            rect(ax,start+j*5.65,63.0,5.0,.85,source_inks[src])
        text(ax,x,67.2,label,8.2,color='#AD233B' if marked and label == 'Common profile' else DARK,weight='bold',align='center')
        curve([(x,70.3),(x,74.6),(75,70.5),(75,76.0)],'#88a5a2',.68)
    dot(ax,75,76,.85,TEAL)
    text(ax,75,79.5,TEXT['fit'],11.4,TEAL,'bold','center')
    text(ax,75,84.1,TEXT['selection'],7.9,MID,align='center')
    text(ax,75,88.2,TEXT['sequence'],7.9,MID,align='center')

    # The two tracks depict forecasts for the same endpoint, not paths of hypothetical values.
    rect(ax,3.5,91.2,143,22.4,PALE)
    text(ax,7,94.5,TEXT['origin'],7.6,MID)
    text(ax,10.8,103.5,TEXT['starting_value'],15.4)
    curve([(19.0,101.9),(25,101.9),(23.6,96.4),(30,96.4)],TEAL,1.0)
    curve([(19.0,101.9),(25,101.9),(23.6,107.1),(30,107.1)],MID,.86)
    dot(ax,19.0,101.9,.89,DARK)
    text(ax,32,96.4,TEXT['model'],8.2,TEAL,'bold')
    text(ax,32,107.1,TEXT['persistence'],8.2,MID,'bold')
    text(ax,58.5,96.4,TEXT['model_value'],11.9)
    text(ax,58.5,107.1,TEXT['unchanged'],11.9)
    curve([(88.3,96.4),(92.5,96.4),(92.7,101.9),(97.7,101.9)],TEAL,1.0)
    curve([(88.3,107.1),(92.5,107.1),(92.7,101.9),(97.7,101.9)],MID,.86)
    arrow(ax,(97,101.9),(101.2,101.9),DARK,1.0,6.8)
    text(ax,104,94.3,TEXT['observed'],7.6,MID)
    text(ax,104,100.2,TEXT['compare'],8.0,weight='bold')
    text(ax,104,104.8,TEXT['against']+' '+TEXT['endpoint_value'],8.0)
    text(ax,104,109.6,TEXT['equation'],9.35,TEAL)

    for x,phase,dates,ink in zip((3.5,52.5,101.5),TEXT['timeline'],TEXT['dates'],(TEAL,DARK,AMBER)):
        line(ax,(x,118.4),(x+45,118.4),ink,1.0)
        text(ax,x,122.2,phase,8.65,ink,'bold')
        text(ax,x,127.5,dates,7.8,MID)
    save(fig,'study_overview_marked' if marked else 'study_overview',TEXT['overview'])


def preprocessing():
    fig, ax = page(130)
    text(ax,3.5,5.8,TEXT['preprocessing'],13.4,serif=True)
    centers = [25.5,75,124.5]
    for x,label,detail in zip(centers,TEXT['linked_sources'],TEXT['identifiers']):
        text(ax,x,17,label,9.8,weight='bold',align='center')
        text(ax,x,22.7,detail,7.6,MID,align='center')
        line(ax,(x,26.4),(x,30.4),RULE,.72)
        dot(ax,x,26.4,.66,TEAL)
    line(ax,(centers[0],30.4),(centers[-1],30.4),RULE,.72)
    arrow(ax,(75,30.4),(75,34.1),TEAL,.78,6)
    text(ax,75,38.5,TEXT['linked'],13.1,TEAL,'bold','center')
    text(ax,75,45.2,TEXT['eligible'],8.1,MID,align='center')
    line(ax,(75,48.3),(75,51.2),RULE,.72)
    line(ax,(42,51.2),(115,51.2),RULE,.72)
    for x in (42,115):
        arrow(ax,(x,51.2),(x,55.2),MID,.78,6)

    rect(ax,3.5,56.5,78,37.7,PALE)
    rect(ax,83.5,56.5,63,37.7,WARM)
    line(ax,(3.5,56.5),(81.5,56.5),TEAL,.98)
    line(ax,(83.5,56.5),(146.5,56.5),AMBER,.98)
    text(ax,7,62.5,TEXT['predictors']+'  '+TEXT['x'],10.8,TEAL,'bold')
    text(ax,78,62.5,TEXT['at_t'],8.1,MID,align='right')
    text(ax,87,62.5,TEXT['outcome']+'  '+TEXT['y'],10.8,AMBER,'bold')
    text(ax,143,62.5,TEXT['at_h'],8.1,MID,align='right')
    for yy,abbr,label in zip((70.3,76.7,83.1,89.5),TEXT['tags'],TEXT['histories']):
        text(ax,7,yy,abbr,7.8,TEAL,'bold')
        text(ax,14.4,yy,label,8)
    text(ax,87,71.1,TEXT['equation'],14.0,DARK)
    for yy,label in zip((79.2,84.1,89),TEXT['carry']):
        text(ax,87,yy,label,7.9)
    text(ax,3.5,102,TEXT['validation_title'],10.6,weight='bold')
    for x,heading,body,ink in zip((3.5,52.5,101.5),TEXT['fit_labels'],TEXT['fit_actions'],(TEAL,DARK,AMBER)):
        line(ax,(x,107),(x+45,107),ink,1.15)
        text(ax,x,111.8,heading,8.8,ink,weight='bold')
        text(ax,x,117,body,7.8,MID)
    text(ax,3.5,122.5,TEXT['selection_note'],8.1)
    text(ax,3.5,127,TEXT['availability'],8.1)
    save(fig,'preprocessing',TEXT['preprocessing'])


def save(fig, filename, title):
    fig.savefig(HERE/(filename+'.pdf'),metadata={'Title':title,'Creator':'Matplotlib',
                                                  'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path('results/diagrams'))
    HERE = cli.parse_args().out
    HERE.mkdir(parents=True, exist_ok=True)
    overview()
    overview(marked=True)
    preprocessing()
