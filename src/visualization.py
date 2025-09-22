import numpy as np
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import tabulate


def plot_ROC_comparison(y, pred_list, methods):
    assert type(pred_list) == list or type(pred_list) == np.ndarray
    assert len(pred_list) > 0
    assert type(pred_list[0]) == list or type(pred_list[0]) == np.ndarray

    num_rocs = len(pred_list)
    for i in range(num_rocs):
        fpr, tpr, _ = roc_curve(y, pred_list[i])
        roc_auc = auc(fpr, tpr)
        plt.plot(
            fpr, tpr,
            lw=2,
            label=f"{methods[i]} (AUC = {roc_auc:.4f})"
        )

        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title("ROC Curve Comparison", fontsize=14)
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.7)

    plt.show()


def print_results(scores_list, labels):
    results = []
    headers = ["Model"]
    for i in range(len(scores_list)):
        row = [labels[i]]
        for m, val in scores_list[i].items():
            row.append(f'{val:.4f}')
            if i == 0:
                headers.append(m)
        results.append(row)
    
    print(tabulate.tabulate(results, headers=headers, tablefmt="github"))