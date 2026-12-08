import pandas as pd
import seaborn as sns
from statannotations.Annotator import Annotator


def boxplot_with_pvals(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    hue_order,
    show_p: bool = True,
    test: str = "t-test_paired",
    compare_to_cdslm_only=False,
    palette="deep",
    size=5,
):
    """
    Plots a barplot for a set of variables with optional p values.
    If there is no distinct x, can pass x = hue.
    """
    if hue == x:
        matching_hue = True
        new_hue = "_"
        legend = None
    else:
        matching_hue = False
        new_hue = hue
        legend = "auto"

    ax = sns.boxplot(
        data=data, x=x, y=y, hue=hue, palette=palette, showfliers=False, legend=legend
    )
    ax.legend(loc="upper right")

    if size == 2:
        jitter = 0.25
        alpha = 0.5
    else:
        jitter = True
        alpha = 0.6

    sns.stripplot(
        data=data,
        x=x,
        y=y,
        hue=new_hue,
        dodge=True,
        jitter=jitter,
        alpha=alpha,
        ax=ax,
        palette=sns.color_palette(["black" for item in hue_order]),
        legend=None,
        s=size,
    )

    if show_p:
        legend = ax.legend_

        species_list = data[x].unique()
        pairs = []

        # Build pair list: all pairwise comparisons within each species
        if not matching_hue:
            for species in species_list:
                if not compare_to_cdslm_only:
                    for i in range(len(hue_order)):
                        for j in range(i + 1, len(hue_order)):
                            pairs.append(
                                ((species, hue_order[i]), (species, hue_order[j]))
                            )
                else:
                    i = 0
                    for j in range(i + 1, len(hue_order)):
                        pairs.append(((species, hue_order[i]), (species, hue_order[j])))
        else:
            for i in range(len(hue_order)):
                for j in range(i + 1, len(hue_order)):
                    pairs.append((hue_order[i], hue_order[j]))

        # Add statistical annotations
        annotator = Annotator(
            ax, pairs, data=data, x=x, y=y, hue=hue, hue_order=hue_order
        )  # x=x
        annotator.configure(
            test=test,
            text_format="simple",
            loc="inside",
            verbose=1,
            hide_non_significant=True,
        )

        annotator.apply_test()
        for i in range(len(annotator.annotations)):
            pval = annotator.annotations[i].data.pvalue
            if pval < 0.05:
                annot = f"p = {pval:.0e}" if pval < 0.01 else f"p = {pval:.3f}"
                annotator.annotations[i].is_custom = annot
                annotator.annotations[i].data = annot
        annotator.annotate()
    return ax
