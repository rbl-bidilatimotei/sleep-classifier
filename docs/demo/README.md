# Reviewer demo

Open [index.html](index.html) in a browser from a local checkout. The page works offline.

1. Review the pooled accuracy and macro-F1 for the fixed-lag motion recipe.
2. Select **By participant** to give each participant with targets for that stage equal weight.
3. Open the participant omission panel to see the observed score ranges.
4. Compare the healthy and fault cases in the CPU service recovery table.
5. Follow the evidence links for the full methods and the verified offline handoff.

The scores come from five grouped development folds. The final test remains reserved.
The CPU audit used a frozen bundle and verified recovery from one lost reply.
It is evidence for that fault case. A production deployment still needs an agreed
client contract, operating limits, and service acceptance criteria.

To rebuild the page and check the recorded output, run these commands from the checkout root.

```bash
python3 -S scripts/build_results_demo.py
python3 -S scripts/build_results_demo.py --check
```

The builder uses three tracked aggregate reports. It requires no additional Python packages.
