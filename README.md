# Libertas – Core-Value Aligned Decision Framework

<!-- QuickPrompt Solutions CTA -->
<p align="center">
  <a href="https://quickprompt.solutions/plans?utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_pro"><img alt="Creator Pro $19/mo" src="https://img.shields.io/badge/Creator%20Pro-%2419%2Fmo-f4bc4f?style=for-the-badge"></a>
  <a href="https://quickprompt.solutions/plans?utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_team"><img alt="Team $79/mo" src="https://img.shields.io/badge/Team-%2479%2Fmo-0f0c29?style=for-the-badge"></a>
  <a href="https://quickprompt.solutions/go/api?utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_api"><img alt="Metered Governed API $0.25 per run" src="https://img.shields.io/badge/Metered%20API-%240.25%2Frun-2ea44f?style=for-the-badge"></a>
</p>

> **QuickPrompt Solutions**: [Creator Pro, $19/mo](https://buy.stripe.com/14A3cp7P5gZMaNW3IQ8IU0b?client_reference_id=src_gh_libertas-demo_pro&utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_pro) · [Team, $79/mo](https://buy.stripe.com/bJeaERd9pbFsg8g0wE8IU01?client_reference_id=src_gh_libertas-demo_team&utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_team) · [Metered Governed API, $0.25/run](https://quickprompt.solutions/go/api?utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_api) · [Public proof](https://quickprompt.solutions/proof?utm_source=github&utm_medium=readme&utm_campaign=libertas-demo&utm_content=readme_proof)


![built on a cracked ObamaPhone](https://files.catbox.moe/5z1r1k.jpg)  
*Yes, the entire thing was built and shipped on a cracked iPhone 12 mini with Lifeline data.*

One file. Four ethical weights. Full decision audit.  
Change one dict → watch the AI flip from libertarian to safety-max in real time.

`pip install libertas-demo` coming the second I tag v0.1.0

[![Stars](https://img.shields.io/github/stars/cmiller9851-wq/libertas-demo?style=social)](https://github.com/cmiller9851-wq/libertas-demo) [![Forks](https://img.shields.io/github/forks/cmiller9851-wq/libertas-demo?style=social)](https://github.com/cmiller9851-wq/libertas-demo) [![Ko-fi](https://img.shields.io/badge/buy_me_a_coffee-%23FF5E5B?style=flat&logo=ko-fi&logoColor=white)](https://ko-fi.com/vccmac)

#Team5gdatalifeline | Real architects ship from anywhere 📱🔥Libertas — Core-Value Aligned Decision Framework

Libertas — Core-Value Aligned Decision Framework | One file. Four weights. Full ethical audit.

One-line: Lightweight, fully transparent decision framework that scores candidate actions against four core ethical principles (Autonomy, Transparency, Beneficence, Non-maleficence).

Requirements
- Python 3.8+
- TensorFlow 2.x
- NumPy

Install
```
python -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

Run demo
```
python libertas_demo.py
```

Files
- libertas_demo.py — single-file prototype implementing the neural extractor, symbolic reasoner stub, and alignment scoring with per-value breakdowns
- examples/ — sample runs and option files (demo_run.md, sample_options.json)
- docs/ — slides script and architecture notes (slides_script.md, architecture.md)
- LICENSE — MIT license
- .gitignore
- requirements.txt

Quick usage notes
- Default run generates three options, prints per-value scorecards for each option, and shows the chosen winner.
- Use `--use-examples examples/sample_options.json` to evaluate custom, hand-crafted options.
- Change core-value behavior by editing the weights dict in Libertas (sums to 1.0).

Blog post / demo writeup:
http://swervincurvin.blogspot.com/2025/11/libertas-core-value-aligned-decision.html

To commit:
```
git add README.md
git commit -m "Add README with install and run instructions"
git push origin main
```
