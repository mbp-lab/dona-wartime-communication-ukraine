# Changes in Private Messaging Among Young Ukrainian Instagram Users Following Russia's Full-Scale Invasion of Ukraine

Welcome to the the analysis code of the paper "Changes in Private Messaging Among Young Ukrainian Instagram Users Following Russia's Full-Scale Invasion of Ukraine" by Hakobyan et al. 2026. 

The code aims to provide the methodological and analytical approach that resulted in the figures and results of the paper. To protect participants’ privacy, we do not share the original messaging data. The [simulated data](data/simulated/) let you run the full workflow and check how the methods work. The resulting figures and estimates will differ from those in the paper.


## Getting started

We tested the workflow with Python 3.14.6. Create and activate a fresh Python environment, then run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open [code/scripts](code/scripts/) in JupyterLab and run all cells in each notebook in order.

1. **1-preprocessing** cleans the data and selects eligible donations.
2. **2-donation-summary** summarizes the samples and plots weekly messaging activity.
3. **3-ITS-analysis** estimates changes in activity levels and trends.
4. **3a-its-window-sweep** checks how the estimates vary with the observation window.
5. **4-plot-and-report** generates the final figures and coefficient tables.

Keep the default settings on your first run. The notebooks create `results/` and `reports/` automatically.

Need help setting up your environment? Give your preferred AI assistant this README, [requirements.txt](requirements.txt), your operating system, and any error message. Ask it to check that Jupyter is using the environment where you installed the packages. Remove personal paths and private data before sharing.

## Contact

**Dr. Olya Hakobyan**<br>
Postdoctoral researcher at the Human-Centered Artificial Intelligence: Multimodal Behavior Processing Group<br>
**Email:** [olya.hakobyan@uni-bielefeld.de](mailto:olya.hakobyan@uni-bielefeld.de)<br>
**Address:** Inspiration 1, CITEC 3-109<br>
Technical Faculty – Bielefeld University, Germany
