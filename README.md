<div align="center">

<img width="100%" alt="Four-Step Image Studio" src="https://capsule-render.vercel.app/api?type=waving&color=0:0f1030,100:ff77c8&height=220&section=header&text=Four-Step%20Image%20Studio&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Generate%20an%20image%20in%20four%20steps%2C%20then%20keep%20editing%20it%20by%20prompt&descSize=17&descAlignY=58"/>

<img alt="Four inference steps / Keep talking to your image / Runs on your own GPU" src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&pause=900&color=ff77c8&center=true&vCenter=true&width=700&lines=Four+inference+steps;Keep+talking+to+your+image;Runs+on+your+own+GPU"/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Diffusers](https://img.shields.io/badge/Diffusers-FFB000?style=for-the-badge&logo=huggingface&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-222222?style=for-the-badge&logo=ollama&logoColor=white)

### [🚀 Open the live demo](https://imggen-showcase.vercel.app)

<a href="https://imggen-showcase.vercel.app"><img width="92%" alt="Screenshot of the Four-Step Image Studio web demo" src="docs/showcase/hero.jpg"/></a>

</div>

---

## ✨ What it does

A latent consistency model draws a first picture and each new prompt reshapes it, with an optional local language model to expand your prompt.

| | Feature | Detail |
|:-:|---|---|
| ⚡ | **LCM** | DreamShaper v7 at 512×512 in 4 steps |
| 🔄 | **Iterative** | Later prompts run image-to-image |
| 💬 | **Prompt expansion** | Mistral through Ollama, optional |

## 🧭 How it works

```mermaid
flowchart LR
  P[Your prompt] --> M[Mistral, optional]
  M --> C{Image exists?}
  C -->|no| T[Text to image]
  C -->|yes| I[Image to image]
  T --> R[Result]
  I --> R
```



## ⚡ Run it

```bash
git clone https://github.com/rohithsuresh21/IMG_acceleration.git
cd IMG_acceleration
git checkout showcase-v2
start-studio.bat   # Windows with an NVIDIA GPU
```

## 🔍 Good to know

- The website is a front end: generation needs the server running on your GPU computer.
- The one-click launcher has not been tested end to end yet.
- The launcher and web demo are on the `showcase-v2` branch.

---

<div align="center">

Built by **[Rohith M S](https://github.com/rohithsuresh21)** · IIT Indore

<img width="100%" alt="" src="https://capsule-render.vercel.app/api?type=waving&color=0:ff77c8,100:0f1030&height=100&section=footer"/>

</div>
