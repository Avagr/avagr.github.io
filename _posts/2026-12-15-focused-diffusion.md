---
layout: blog_post
title: 'Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking'
date: 2026-12-15
permalink: /focused-diffusion/
tags:
  - Vision-Language Models
  - Discrete Diffusion
links:
  arXiv: https://arxiv.org/abs/2612.27166
  Code: https://github.com/Avagr/FoDi
  Models: https://huggingface.co/collections/Avagr/fodi
excerpt: >-
  We propose Focused Diffusion (FoDi), an approach that shifts the masking during the training of
  discrete diffusion vision-language models towards multimodally important tokens. Models converted
  with FoDi consistently outperform discrete diffusion VLMs trained with uniform masking, resulting
  in new state-of-the-art diffusion VLMs at the 4B and 8B scales.
---
{% assign img = '/assets/images/blog/focused-diffusion' | relative_url %}

<p class="lead mb-1">Alexander Agroskin, <a href="https://hildekuehne.github.io/about.html">Hilde Kühne</a></p>
<p class="text-muted">University of Tübingen, Tübingen AI Center</p>

## Abstract

We propose **Fo**cused **Di**ffusion (FoDi), an approach to training discrete diffusion vision-language models (VLMs) that shifts the masking during training towards multimodally important tokens.
Using the priors of autoregressive multimodal models, we score every token in the training corpus and increase the masking probability for those with higher scores.
Autoregressive VLMs converted into discrete diffusion VLMs with FoDi consistently outperform those trained with uniform masking across different inference budgets, resulting in new state-of-the-art diffusion VLMs at the 4B and 8B scales.

## Motivation

Current VLM architectures predominantly rely on autoregressive large language models (AR LLMs) as text decoders and thus generate their responses one token at a time.
Discrete diffusion language models offer an alternative: starting from a fully masked response, they iteratively unmask it and generate a variable number of tokens per forward pass based on the model's confidence, which allows for trading off quality against speed at inference time.
However, the typical diffusion loss is sparse: at every training step, the model reconstructs only a subset of the input tokens, whereas teacher forcing in AR LLMs provides a training signal for every token in the sequence.
Moreover, the masked subset is typically chosen uniformly at random, without any regard for the informativeness of the selected tokens.
In multimodal applications, this loss sparsity is exacerbated by the imbalance within most vision-language training samples -- the majority of tokens in a typical image description depend significantly more on the language context than on the visual input.
A sparse loss is therefore less likely to promote the reconstruction of multimodally critical tokens at training time, which further degrades the downstream multimodal performance.

## Method

<figure class="figure d-block text-center">
  <a href="{{ img }}/pipeline.webp"><img src="{{ img }}/pipeline.webp" alt="Three-stage pipeline diagram: scoring with a frozen autoregressive teacher on a clean and a blurred image, focused masking that reweighs the masking probability of every token, and discrete diffusion training on the masked tokens."></a>
  <figcaption class="figure-caption text-left"><strong>Figure 1.</strong> A visualization of the three stages of the FoDi pipeline. In the first stage, we use an autoregressive VLM with a clean and blurred image to obtain per-token VIG scores based on the perplexity gap. In the second stage, we use the VIG scores to reweigh the masking probability of every token. The third stage follows the standard discrete diffusion training procedure. Note how masking both the frequently co-occurring “hedgehog” and “grass” tokens removes the non-visual animal-habitat correlation and leaves only the image as a source of information for the model to reconstruct the tokens.</figcaption>
</figure>

### Visual Importance Scoring

To estimate the cross-modal importance of every token in the sequence $\mathbf{y}=(y_1, \dots, y_N)$, we measure how much its prediction depends on the visual content of the input image $I$.
For this purpose, we use the Visual Information Gain (VIG) score proposed by Lee and Hwang, where a heavy Gaussian blur is applied to $I$, resulting in an image $I^\ast$ that preserves only its coarse color layout.
The VIG score is then defined as the log-ratio of the token perplexities $PPL_\phi$ under the blurred and the original image, computed by a teacher autoregressive model $\phi$:

<div>
$$ s_\ell = \log \left(\frac{PPL_\phi(y_\ell\ |\ y_{&lt;\ell}, I^\ast) }{PPL_\phi(y_\ell\ |\ y_{&lt;\ell}, I)}\right). $$
</div>

A higher score indicates that the image content makes the token more predictable, while tokens that can be autoregressively inferred from the language context alone receive scores close to $0$.
Figure 2 shows the scores of the individual tokens for two training captions.

<figure class="figure d-block">
  <div class="row">
    <div class="col-md">
      <a href="{{ img }}/vig_ad.jpg"><img class="d-block mx-auto" style="height: 16rem; object-fit: contain" src="{{ img }}/vig_ad.jpg" alt="A full-page vintage magazine advertisement headed “Clover Club Ensemble”, with three illustrated men in loungewear."></a>
      <p class="text-monospace small">
        <span style="background-color:#fff3ec">This</span> <span style="background-color:#ebf1ff">image</span> <span style="background-color:#fff7f2">is</span> <span style="background-color:#ffebde">a</span> <span style="background-color:#fe9e62">full</span><span style="background-color:#fe904c">-page</span> <span style="background-color:#ffd7be">advertisement</span> <span style="background-color:#fe9b5e">from</span> <span style="background-color:#fcfdff">an</span> <span style="background-color:#fffefe">old</span> <span style="background-color:#ffcfb2">issue</span> <span style="background-color:#fffefe">of</span> <span style="background-color:#fea066">Es</span><span style="background-color:#fffefe">quire</span>
        <span style="background-color:#fffdfc">magazine</span><span style="background-color:#fff7f2">,</span> <span style="background-color:#ffd5bc">specifically</span> <span style="background-color:#ffc39e">page</span> <span style="background-color:#ffe7d8">1</span><span style="background-color:#ffd4ba">1</span><span style="background-color:#ffcfb2">2</span> <span style="background-color:#fff3ec">as</span> <span style="background-color:#fffcfa">noted</span> <span style="background-color:#fff3ec">in</span> <span style="background-color:#d3dfff">a</span> <span style="background-color:#ffd8c0">small</span> <span style="background-color:#ffd9c2">black</span> <span style="background-color:#ffe9dc">font</span> <span style="background-color:#fffefe">in</span> <span style="background-color:#fffefe">the</span>
        <span style="background-color:#fff2ea">upper</span> <span style="background-color:#fff1e8">left</span> <span style="background-color:#fff8f4">corner</span><span style="background-color:#fbfcff">.</span> <span style="background-color:#fafbff">The</span> <span style="background-color:#ffc39e">magazine</span><span style="background-color:#fff0e6">'s</span> <span style="background-color:#ffc5a2">name</span><span style="background-color:#fff7f2">,</span> <span style="background-color:#fcfdff">Es</span><span style="background-color:#feffff">quire</span><span style="background-color:#fffefe">,</span> <span style="background-color:#fff7f2">appears</span> <span style="background-color:#fff1e8">in</span> <span style="background-color:#f7f9ff">a</span> <span style="background-color:#ffcdae">small</span> <span style="background-color:#e7eeff">serif</span>
        <span style="background-color:#fffdfc">font</span> <span style="background-color:#ffe3d2">in</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fff4ee">upper</span> <span style="background-color:#fffdfc">right</span> <span style="background-color:#feffff">corner</span><span style="background-color:#fffcfa">.</span> <span style="background-color:#ffcdae">Domin</span><span style="background-color:#fffefe">ating</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#f0f4ff">page</span> <span style="background-color:#fcfdff">is</span> <span style="background-color:#f3f7ff">a</span> <span style="background-color:#feffff">large</span> <span style="background-color:#fe8134">header</span> <span style="background-color:#ffdac4">in</span>
        <span style="background-color:#ffd9c2">dark</span> <span style="background-color:#ffe1ce">gray</span> <span style="background-color:#feffff">text</span> <span style="background-color:#fffcfa">that</span> <span style="background-color:#fffdfc">reads</span> <span style="background-color:#fff7f2">"</span><span style="background-color:#fe6100">Clo</span><span style="background-color:#fe9350">ver</span> <span style="background-color:#fea56e">Club</span> <span style="background-color:#fe6100">Ensemble</span><span style="background-color:#ffe2d0">,"</span> <span style="background-color:#ffe7d8">with</span> <span style="background-color:#ffddc8">a</span> <span style="background-color:#fe8032">blue</span> <span style="background-color:#fe6100">clo</span><span style="background-color:#feffff">ver</span>
        <span style="background-color:#ffe8da">symbol</span> <span style="background-color:#fff1e8">placed</span> <span style="background-color:#ffc39e">between</span> <span style="background-color:#edf2ff">the</span> <span style="background-color:#fffefe">words</span> <span style="background-color:#fffcfa">"</span><span style="background-color:#fdfeff">Clo</span><span style="background-color:#fffefe">ver</span><span style="background-color:#e0e9ff">"</span> <span style="background-color:#fffefe">and</span> <span style="background-color:#fffefe">"</span><span style="background-color:#fffefe">Club</span><span style="background-color:#fdfeff">."</span> <span style="background-color:#fdfeff">Below</span> <span style="background-color:#f2f6ff">the</span> <span style="background-color:#fffdfc">title</span><span style="background-color:#fffbf8">,</span>
        <span style="background-color:#ffe6d6">handwritten</span> <span style="background-color:#ffe1ce">black</span> <span style="background-color:#fcfdff">text</span> <span style="background-color:#fff8f4">states</span><span style="background-color:#fff4ee">,</span> <span style="background-color:#ffe9dc">“</span><span style="background-color:#ffc5a2">A</span> <span style="background-color:#fe6100">B</span><span style="background-color:#fe6100">VD</span> <span style="background-color:#fe7a28">Exclusive</span><span style="background-color:#ebf1ff">.</span> <span style="background-color:#fe6100">That</span><span style="background-color:#ffede2">'s</span> <span style="background-color:#fe6100">front</span> <span style="background-color:#ffc5a2">page</span> <span style="background-color:#ffdac4">news</span>
        <span style="background-color:#fea36a">for</span> <span style="background-color:#fe995a">men</span><span style="background-color:#ffd9c2">.”</span> <span style="background-color:#fffdfc">The</span> <span style="background-color:#ffe6d6">advertisement</span> <span style="background-color:#fff0e6">features</span> <span style="background-color:#ffc39e">three</span> <span style="background-color:#fea168">illustrated</span> <span style="background-color:#ffe8da">men</span> <span style="background-color:#fafbff">in</span> <span style="background-color:#ffe8da">stylish</span>
        <span style="background-color:#ffb88c">loung</span><span style="background-color:#fffefe">ewear</span><span style="background-color:#ffeee4">.</span> <span style="background-color:#ffe1ce">On</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#f3f7ff">left</span> <span style="background-color:#ffece0">side</span><span style="background-color:#fffbf8">,</span> <span style="background-color:#f3f7ff">a</span> <span style="background-color:#feffff">man</span> <span style="background-color:#f2f6ff">is</span> <span style="background-color:#f3f7ff">depicted</span> <span style="background-color:#fff0e6">in</span> <span style="background-color:#fff7f2">a</span> <span style="background-color:#f2f6ff">dark</span> <span style="background-color:#ffede2">blue</span> <span style="background-color:#ffcaaa">robe</span>
        <span style="background-color:#feaa76">adorned</span> <span style="background-color:#fffefe">with</span> <span style="background-color:#fafbff">a</span> <span style="background-color:#ffe1ce">white</span> <span style="background-color:#feaa76">clo</span><span style="background-color:#fffefe">ver</span> <span style="background-color:#ffbf98">pattern</span><span style="background-color:#fbfcff">.</span> <span style="background-color:#f8faff">This</span> <span style="background-color:#ffe3d2">same</span> <span style="background-color:#ffb78a">pattern</span> <span style="background-color:#fff9f6">is</span> <span style="background-color:#ffe1ce">seen</span> <span style="background-color:#fffdfc">on</span> <span style="background-color:#fff8f4">the</span>
        <span style="background-color:#fea36a">shorts</span> <span style="background-color:#fff6f0">of</span> <span style="background-color:#e9efff">the</span> <span style="background-color:#f5f8ff">man</span> <span style="background-color:#fff6f0">in</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fbfcff">center</span><span style="background-color:#fffbf8">,</span> <span style="background-color:#fffdfc">who</span> <span style="background-color:#e4ebff">pairs</span> <span style="background-color:#fffdfc">them</span> <span style="background-color:#fffefe">with</span> <span style="background-color:#fff6f0">a</span> <span style="background-color:#ffe2d0">white</span> <span style="background-color:#ffcfb2">tank</span> <span style="background-color:#fffefe">top</span> <span style="background-color:#ffdfcc">and</span>
        <span style="background-color:#fe8b44">holds</span> <span style="background-color:#fffdfc">a</span> <span style="background-color:#fe6b10">tennis</span> <span style="background-color:#fffefe">racket</span><span style="background-color:#fff9f6">.</span> <span style="background-color:#fffcfa">To</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#feffff">right</span><span style="background-color:#feffff">,</span> <span style="background-color:#fff1e8">a</span> <span style="background-color:#fea56e">tall</span><span style="background-color:#fffdfc">,</span> <span style="background-color:#d6e2ff">lean</span> <span style="background-color:#fdfeff">man</span> <span style="background-color:#ffe3d2">with</span> <span style="background-color:#ffece0">slick</span><span style="background-color:#fffefe">ed</span><span style="background-color:#feffff">-back</span>
        <span style="background-color:#ffb384">blonde</span> <span style="background-color:#fffefe">hair</span> <span style="background-color:#f2f6ff">wears</span> <span style="background-color:#f7f9ff">a</span> <span style="background-color:#fe9858">full</span> <span style="background-color:#ffcfb2">dark</span> <span style="background-color:#fffdfc">blue</span> <span style="background-color:#fe7724">paj</span><span style="background-color:#fffefe">ama</span> <span style="background-color:#fff9f6">set</span> <span style="background-color:#ffc39e">featuring</span> <span style="background-color:#fff7f2">the</span> <span style="background-color:#ffe7d8">same</span> <span style="background-color:#e6edff">clo</span><span style="background-color:#fffefe">ver</span>
        <span style="background-color:#f0f4ff">motif</span><span style="background-color:#f8faff">.</span> <span style="background-color:#e4ebff">The</span> <span style="background-color:#ffece0">men</span> <span style="background-color:#fcfdff">are</span> <span style="background-color:#ffe8da">portrayed</span> <span style="background-color:#fff4ee">confidently</span><span style="background-color:#fff9f6">,</span> <span style="background-color:#fffefe">standing</span> <span style="background-color:#fff3ec">with</span> <span style="background-color:#fcfdff">their</span> <span style="background-color:#ffeee4">hands</span> <span style="background-color:#fffcfa">on</span>
        <span style="background-color:#fffefe">their</span> <span style="background-color:#f6f8ff">wa</span><span style="background-color:#fffefe">ists</span><span style="background-color:#f3f7ff">,</span> <span style="background-color:#fbfcff">ex</span><span style="background-color:#feffff">uding</span> <span style="background-color:#fdfeff">a</span> <span style="background-color:#fff7f2">sense</span> <span style="background-color:#feffff">of</span> <span style="background-color:#ffede2">style</span> <span style="background-color:#feffff">and</span> <span style="background-color:#edf2ff">leisure</span><span style="background-color:#ffe3d2">.</span> <span style="background-color:#ffccac">B</span><span style="background-color:#fffefe">ene</span><span style="background-color:#feffff">ath</span> <span style="background-color:#ffe6d6">these</span>
        <span style="background-color:#fffdfc">illustrations</span><span style="background-color:#f5f8ff">,</span> <span style="background-color:#ffede2">there</span> <span style="background-color:#ffdac4">are</span> <span style="background-color:#a0baff">captions</span> <span style="background-color:#fffcfa">with</span> <span style="background-color:#f2f6ff">details</span> <span style="background-color:#ffdac4">and</span> <span style="background-color:#f2f6ff">prices</span> <span style="background-color:#ffe2d0">of</span> <span style="background-color:#fffdfc">the</span> <span style="background-color:#fffbf8">clothing</span>
        <span style="background-color:#fffdfc">items</span><span style="background-color:#fff8f4">.</span> <span style="background-color:#ffb88c">At</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fffdfc">bottom</span> <span style="background-color:#fff6f0">of</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fff8f4">page</span><span style="background-color:#feffff">,</span> <span style="background-color:#fff6f0">a</span> <span style="background-color:#feae7c">gray</span> <span style="background-color:#ffdac4">banner</span> <span style="background-color:#fe9a5c">showcases</span> <span style="background-color:#ffe4d4">various</span> <span style="background-color:#f5f8ff">men</span>
        <span style="background-color:#ffbe96">modeling</span> <span style="background-color:#ffe3d2">different</span> <span style="background-color:#fffefe">garments</span> <span style="background-color:#fff8f4">accompanied</span> <span style="background-color:#feffff">by</span> <span style="background-color:#fff3ec">a</span> <span style="background-color:#b9ccff">description</span> <span style="background-color:#ffeee4">stating</span><span style="background-color:#fff9f6">,</span> <span style="background-color:#feffff">"</span><span style="background-color:#fe6100">Rob</span><span style="background-color:#fff4ee">es</span><span style="background-color:#fff3ec">,</span>
        <span style="background-color:#fe6100">knit</span> <span style="background-color:#fe6100">brief</span><span style="background-color:#fffefe">s</span><span style="background-color:#fffefe">,</span> <span style="background-color:#ffbd94">paj</span><span style="background-color:#ffe7d8">amas</span><span style="background-color:#fcfdff">,</span> <span style="background-color:#feaf7e">shorts</span><span style="background-color:#fffcfa">,</span> <span style="background-color:#fe7b2a">swims</span><span style="background-color:#fffdfc">uits</span><span style="background-color:#fffbf8">,</span> <span style="background-color:#fe6100">r</span><span style="background-color:#fe6100">ugg</span><span style="background-color:#ffe3d2">ers</span><span style="background-color:#ffe3d2">—</span><span style="background-color:#fe8e48">made</span> <span style="background-color:#ffe3d2">for</span> <span style="background-color:#ffe4d4">the</span> <span style="background-color:#fe7b2a">B</span><span style="background-color:#fffefe">VD</span> <span style="background-color:#fe6100">Best</span>
        <span style="background-color:#fe6100">Retail</span> <span style="background-color:#fe6100">Trade</span><span style="background-color:#ffd1b4">.”</span> <span style="background-color:#ffddc8">Additional</span> <span style="background-color:#ffe9dc">text</span> <span style="background-color:#ffe6d6">at</span> <span style="background-color:#feffff">the</span> <span style="background-color:#f5f8ff">bottom</span> <span style="background-color:#fff7f2">emphasizes</span><span style="background-color:#ffe6d6">,</span> <span style="background-color:#fffdfc">“</span><span style="background-color:#ffb080">For</span> <span style="background-color:#ffddc8">the</span>
        <span style="background-color:#fe7926">smart</span><span style="background-color:#fe863c">est</span> <span style="background-color:#fe6100">patterns</span><span style="background-color:#ffe4d4">,</span> <span style="background-color:#ffd2b6">the</span> <span style="background-color:#fe7622">newest</span> <span style="background-color:#ffbd94">fabrics</span> <span style="background-color:#fe670a">see</span> <span style="background-color:#e9efff">‘</span><span style="background-color:#ffd3b8">B</span><span style="background-color:#fffefe">VD</span> <span style="background-color:#fe7c2c">Ex</span><span style="background-color:#feffff">clus</span><span style="background-color:#fffefe">ives</span><span style="background-color:#ffe7d8">.’</span><span style="background-color:#fff8f4">”</span>
      </p>
    </div>
    <div class="col-md">
      <a href="{{ img }}/vig_bracelets.jpg"><img class="d-block mx-auto" style="height: 16rem; object-fit: contain" src="{{ img }}/vig_bracelets.jpg" alt="A close-up of a wrist wearing several colorful bracelets with text on them."></a>
      <p class="text-monospace small">
        <span style="background-color:#fcfdff">This</span> <span style="background-color:#ffd7be">low</span><span style="background-color:#fffcfa">-quality</span><span style="background-color:#fff4ee">,</span> <span style="background-color:#ffc9a8">slightly</span> <span style="background-color:#fff4ee">grain</span><span style="background-color:#fffefe">y</span> <span style="background-color:#ffebde">color</span> <span style="background-color:#fffefe">photograph</span> <span style="background-color:#ffdcc6">captures</span> <span style="background-color:#fff8f4">a</span> <span style="background-color:#ffbf98">close</span><span style="background-color:#fffefe">-up</span> <span style="background-color:#fff3ec">of</span>
        <span style="background-color:#fff3ec">a</span> <span style="background-color:#ffbf98">person</span><span style="background-color:#fffbf8">'s</span> <span style="background-color:#fe9656">wrist</span> <span style="background-color:#ffeee4">adorned</span> <span style="background-color:#fffefe">with</span> <span style="background-color:#e6edff">a</span> <span style="background-color:#fe8a42">variety</span> <span style="background-color:#fffefe">of</span> <span style="background-color:#ffeee4">colorful</span> <span style="background-color:#fff6f0">bracelets</span><span style="background-color:#ffddc8">,</span> <span style="background-color:#fffdfc">each</span>
        <span style="background-color:#ffba90">bearing</span> <span style="background-color:#fff4ee">different</span> <span style="background-color:#ffc5a2">text</span> <span style="background-color:#fff6f0">and</span> <span style="background-color:#ffebde">designs</span><span style="background-color:#fffefe">.</span> <span style="background-color:#fe8c46">Starting</span> <span style="background-color:#feffff">from</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fff0e6">top</span><span style="background-color:#fff3ec">,</span> <span style="background-color:#fffcfa">the</span> <span style="background-color:#ffebde">wrist</span>
        <span style="background-color:#fff8f4">features</span> <span style="background-color:#fffbf8">an</span> <span style="background-color:#ffe7d8">orange</span> <span style="background-color:#fead7a">plastic</span> <span style="background-color:#f8faff">bracelet</span> <span style="background-color:#ffeee4">with</span> <span style="background-color:#f5f8ff">the</span> <span style="background-color:#fff9f6">text</span> <span style="background-color:#feffff">"</span><span style="background-color:#ffece0">I</span><span style="background-color:#fe6202">-N</span><span style="background-color:#ffb78a">-D</span><span style="background-color:#fe8e48">-C</span><span style="background-color:#fead7a">-H</span><span style="background-color:#e9efff">."</span> <span style="background-color:#fff9f6">Below</span> <span style="background-color:#feffff">it</span><span style="background-color:#fbfcff">,</span>
        <span style="background-color:#fff4ee">a</span> <span style="background-color:#ffb486">white</span> <span style="background-color:#ffe8da">thinner</span> <span style="background-color:#ffe9dc">band</span> <span style="background-color:#ffd2b6">reads</span> <span style="background-color:#feffff">"</span><span style="background-color:#fe6100">div</span><span style="background-color:#fe6506">ides</span> <span style="background-color:#fe9858">division</span> <span style="background-color:#fe6100">will</span><span style="background-color:#ffccac">"</span> <span style="background-color:#fff7f2">in</span> <span style="background-color:#ffccac">red</span> <span style="background-color:#fbfcff">letter</span><span style="background-color:#feffff">ing</span><span style="background-color:#feffff">.</span>
        <span style="background-color:#f2f6ff">Desc</span><span style="background-color:#feffff">ending</span> <span style="background-color:#feffff">further</span><span style="background-color:#feffff">,</span> <span style="background-color:#fff6f0">there</span> <span style="background-color:#fafbff">is</span> <span style="background-color:#fffdfc">a</span> <span style="background-color:#ffc5a2">bracelet</span> <span style="background-color:#ffcdae">made</span> <span style="background-color:#fcfdff">of</span> <span style="background-color:#fe8e48">letters</span> <span style="background-color:#ffe9dc">followed</span> <span style="background-color:#feffff">by</span> <span style="background-color:#f2f6ff">a</span>
        <span style="background-color:#fbfcff">plastic</span> <span style="background-color:#ffeee4">bracelet</span> <span style="background-color:#fff7f2">with</span> <span style="background-color:#e0e9ff">a</span> <span style="background-color:#fffbf8">rainbow</span> <span style="background-color:#fe9a5c">heart</span> <span style="background-color:#fdfeff">design</span><span style="background-color:#fafbff">.</span> <span style="background-color:#ffe7d8">Next</span><span style="background-color:#fbfcff">,</span> <span style="background-color:#feffff">a</span> <span style="background-color:#ecf1ff">thin</span> <span style="background-color:#ffbb92">red</span> <span style="background-color:#f3f7ff">bracelet</span>
        <span style="background-color:#fffbf8">displays</span> <span style="background-color:#fff6f0">the</span> <span style="background-color:#ffb282">partially</span> <span style="background-color:#fff1e8">visible</span> <span style="background-color:#feffff">text</span> <span style="background-color:#fdfeff">"</span><span style="background-color:#fe6100">who</span> <span style="background-color:#ffc7a4">I</span> <span style="background-color:#fe670a">really</span> <span style="background-color:#fff2ea">am</span><span style="background-color:#fffcfa">."</span> <span style="background-color:#e4ebff">Lower</span> <span style="background-color:#fffdfc">on</span> <span style="background-color:#feffff">the</span> <span style="background-color:#feffff">wrist</span>
        <span style="background-color:#fff9f6">lies</span> <span style="background-color:#fffbf8">a</span> <span style="background-color:#fff1e8">rh</span><span style="background-color:#fffefe">in</span><span style="background-color:#fffefe">estone</span> <span style="background-color:#f6f8ff">bracelet</span> <span style="background-color:#ffb88c">composed</span> <span style="background-color:#fffefe">of</span> <span style="background-color:#feab78">black</span> <span style="background-color:#f5f8ff">and</span> <span style="background-color:#ffcfb2">silver</span> <span style="background-color:#ffd2b6">beads</span><span style="background-color:#e5ecff">,</span> <span style="background-color:#fffdfc">adding</span> <span style="background-color:#fffefe">a</span>
        <span style="background-color:#fcfdff">touch</span> <span style="background-color:#feffff">of</span> <span style="background-color:#ffebde">shine</span><span style="background-color:#fff6f0">.</span> <span style="background-color:#ebf1ff">Tow</span><span style="background-color:#fffefe">ard</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fffdfc">bottom</span> <span style="background-color:#fafbff">of</span> <span style="background-color:#fffefe">the</span> <span style="background-color:#fffdfc">image</span> <span style="background-color:#eff3ff">and</span> <span style="background-color:#d1deff">extending</span> <span style="background-color:#ffe1ce">closer</span> <span style="background-color:#feffff">to</span>
        <span style="background-color:#fffefe">the</span> <span style="background-color:#ffe7d8">elbow</span><span style="background-color:#feffff">,</span> <span style="background-color:#fcfdff">the</span> <span style="background-color:#f3f7ff">wrist</span> <span style="background-color:#f8faff">holds</span> <span style="background-color:#ffe1ce">two</span> <span style="background-color:#ffc4a0">thicker</span> <span style="background-color:#ffe3d2">plastic</span> <span style="background-color:#f8faff">bracelets</span><span style="background-color:#ffe1ce">:</span> <span style="background-color:#ffd8c0">a</span> <span style="background-color:#ffc9a8">green</span> <span style="background-color:#fffefe">one</span>
        <span style="background-color:#feffff">ins</span><span style="background-color:#fffefe">cribed</span> <span style="background-color:#fdfeff">with</span> <span style="background-color:#fe6202">"#</span><span style="background-color:#fe6100">sky</span> <span style="background-color:#fe6100">backstage</span><span style="background-color:#fff8f4">"</span> <span style="background-color:#fcfdff">and</span> <span style="background-color:#fff8f4">a</span> <span style="background-color:#ffece0">pink</span> <span style="background-color:#fffefe">one</span> <span style="background-color:#ffede2">that</span> <span style="background-color:#fff7f2">reads</span> <span style="background-color:#fffcfa">"</span><span style="background-color:#fea670">the</span> <span style="background-color:#fe6100">O</span><span style="background-color:#ffb384">2</span> <span style="background-color:#fe711a">arena</span><span style="background-color:#fff6f0">."</span>
        <span style="background-color:#fff3ec">The</span> <span style="background-color:#ffe8da">wrist</span> <span style="background-color:#ffe9dc">and</span> <span style="background-color:#fbfcff">bracelets</span> <span style="background-color:#f3f7ff">appear</span> <span style="background-color:#ecf1ff">slightly</span> <span style="background-color:#f7f9ff">blurry</span> <span style="background-color:#ffede2">against</span> <span style="background-color:#ffece0">a</span> <span style="background-color:#ffe9dc">dark</span><span style="background-color:#fff2ea">,</span> <span style="background-color:#fff9f6">ind</span><span style="background-color:#fffefe">ist</span><span style="background-color:#feffff">inct</span>
        <span style="background-color:#feffff">background</span><span style="background-color:#feffff">,</span> <span style="background-color:#e7eeff">rendering</span> <span style="background-color:#fff9f6">further</span> <span style="background-color:#fffefe">details</span> <span style="background-color:#f6f8ff">ind</span><span style="background-color:#fffbf8">istinguish</span><span style="background-color:#fffefe">able</span><span style="background-color:#fffefe">.</span>
      </p>
    </div>
  </div>
  <img class="d-block mx-auto" style="width: 24rem" src="{{ img }}/vig_legend.webp" alt="Color scale of the token VIG score in nats, from blue at −7 through white at 0 to orange at 7.">
  <figcaption class="figure-caption"><strong>Figure 2.</strong> Per-token VIG scores of the Molmo2-4B teacher for two PixMo-Cap training captions. Tokens are colored orange where the original image makes them more predictable than the blurred one and blue where it makes them less predictable, and are left white where the image makes no difference. The highest scores fall on the tokens that name objects, their attributes, and the text visible in the image, whereas function words and punctuation stay close to zero.</figcaption>
</figure>

This approach is particularly well-suited to the common practice of initializing diffusion models from pretrained autoregressive models, where the source autoregressive model can be naturally utilized as the teacher without requiring an external scoring model.
Another benefit is the ability to precompute $s_\ell$, reducing the memory requirements and the teacher inference time during training.

### Focused Masking

The standard block discrete diffusion approach partitions a sequence into $L$-token blocks, samples a noise level $t \in (0, 1)$, and masks each position of a block with a special `[MASK]` token with probability $t$.
The model is trained to recover the masked tokens from the noised block and the preceding clean blocks.
FoDi instead uses the VIG scores to reweigh the token masking, so that tokens with higher scores are masked more often.
We map the scores to masking multipliers

<div>
$$ m_\ell = \max\left(m_{\min}, 1 + \lambda s_\ell\right), $$
</div>

where the *amplifier* $\lambda \geq 0$ controls the strength of the reweighing and the floor $m_{\min} > 0$ keeps the masking probability of every token non-zero.
The uniform masking rate $t$ is then replaced by the position-specific rates

<div>
$$ t_\ell = \min \left(1, \frac{L \, m_\ell}{\sum_{k=1}^{L} m_k} \, t \right), $$
</div>

thus redistributing the masking budget towards the high-scoring tokens while maintaining the expected number of masked tokens at $t\cdot L$ (up to the clamping of the probabilities exceeding $1$).
Setting $\lambda = 0$ recovers uniform masking.
The framework modifies only the sampling of the noise mask during training, leaving the model architecture and the inference procedure unchanged, allowing for synergy with other approaches.

## Experiments

We choose the 4B and 8B variants of Molmo2 as our base models due to their strong performance and fully open pipeline.
Specifically, we initialize from their SFT-stage checkpoints and continue training with the block diffusion objective, with the respective AR Molmo2 models as the teacher $\phi$.
We use the training datasets from the SFT stage of the base models, focusing on general single-image tasks, and train on 644&nbsp;072 samples in total with no multi-stage pipelines.
We set $\lambda = 1$ and $m_{\min} = 0.1$, and the uniform masking baselines are trained in the same setting.
A training run requires 36 and 76 Nvidia GH200 hours for the 4B and 8B models respectively.

We evaluate FoDi and the baselines on the following benchmarks: AI2D and CharXiv for chart and diagram understanding; RealWorldQA (RWQA), BLINK, and MMMU for general single- and multi-image VQA; CVBench for vision-centric VQA; and CaptionQA and CAPabilityBench for captioning quality.
Below we refer to CaptionQA and CAPabilityBench as *caption* datasets and to the rest as *VQA* datasets, with the respective scores denoting the average performance of the model on the subset.

### Comparison to State-of-the-Art

As shown in Table 1, FoDi consistently outperforms the uniform masking baseline and the prior state of the art, matching or surpassing the original AR models.
Although we train on an order of magnitude less data, we exceed the performance of the prior state-of-the-art models by a large margin due to the initialization from a powerful AR model.
The improvement over uniform masking is especially large on CaptionQA and CAPabilityBench, where a language-only judge LLM has to correctly answer questions about the image using only the caption generated by the evaluated VLM.

<figure class="figure d-block">
  <div class="table-responsive">
    <table class="results-table">
      <thead>
        <tr>
          <th>Model</th>
          <th># Training<br>Samples</th>
          <th>AI2D</th>
          <th>CharXiv<br>(Description)</th>
          <th>CharXiv<br>(Reasoning)</th>
          <th>RWQA</th>
          <th>MMMU</th>
          <th>CVBench</th>
          <th>BLINK</th>
          <th>CaptionQA<br>(score)</th>
          <th>CAPability<br>(F1)</th>
          <th>Avg.</th>
        </tr>
      </thead>
      <tbody>
        <tr><th colspan="12" class="text-center font-italic">4B Scale</th></tr>
        <tr class="text-muted"><td>Molmo2-4B (AR)</td><td>-</td><td>85.6</td><td>73.1</td><td>39.0</td><td>74.9</td><td>49.9</td><td>80.1</td><td>56.2</td><td>76.5</td><td>60.0</td><td>66.1</td></tr>
        <tr><td>Fast-dVLM 3B (MDM)</td><td>2M</td><td>79.7</td><td>59.0†</td><td>28.9†</td><td>65.1</td><td>44.6</td><td>71.7†</td><td>45.7†</td><td>59.0†</td><td>43.4†</td><td>55.2</td></tr>
        <tr><td>SDAR-VL-Instruct 4B</td><td>16.4M</td><td>79.1</td><td>52.9†</td><td>33.4†</td><td>67.6</td><td>49.4</td><td>73.1†</td><td>52.8</td><td>65.2†</td><td>54.2†</td><td>58.6</td></tr>
        <tr><td>Uniform Masking 4B</td><td>0.65M</td><td><strong>84.7</strong></td><td>60.7</td><td>39.5</td><td><strong>76.3</strong></td><td>49.8</td><td>80.2</td><td>63.2</td><td>75.6</td><td>58.7</td><td>65.4</td></tr>
        <tr><td><strong>FoDi (ours) 4B</strong></td><td>0.65M</td><td><strong>84.7</strong></td><td><strong>66.5</strong></td><td><strong>42.1</strong></td><td>76.1</td><td><strong>50.8</strong></td><td><strong>81.1</strong></td><td><strong>63.8</strong></td><td><strong>80.5</strong></td><td><strong>64.1</strong></td><td><strong>67.7</strong></td></tr>
        <tr><th colspan="12" class="text-center font-italic">8B Scale</th></tr>
        <tr class="text-muted"><td>Molmo2-8B (AR)</td><td>-</td><td>86.6</td><td>69.1</td><td>40.7</td><td>75.2</td><td>52.6</td><td>83.7</td><td>53.6</td><td>76.4</td><td>60.1</td><td>66.4</td></tr>
        <tr><td>Dream-VL 7B</td><td>10.5M</td><td>80.6</td><td>56.5†</td><td>37.9†</td><td>68.4</td><td>51.8</td><td>74.2†</td><td>49.2†</td><td>50.5†</td><td>39.6†</td><td>56.5</td></tr>
        <tr><td>LLaDA-o 8B</td><td>&gt;50M</td><td>79.3</td><td>64.2†</td><td>38.1†</td><td>64.1†</td><td>44.9</td><td>78.5†</td><td>46.7†</td><td>62.1†</td><td>44.9†</td><td>58.1</td></tr>
        <tr><td>SDAR-VL-Instruct 8B</td><td>16.4M</td><td>79.9</td><td>60.2†</td><td>35.1†</td><td>66.5</td><td><strong>53.0</strong></td><td>75.6†</td><td>52.9</td><td>66.3†</td><td>55.0†</td><td>60.5</td></tr>
        <tr><td>Uniform Masking 8B</td><td>0.65M</td><td><strong>86.4</strong></td><td>63.5</td><td>41.4</td><td>76.1</td><td>51.3</td><td>82.2</td><td>60.2</td><td>76.3</td><td>60.8</td><td>66.5</td></tr>
        <tr><td><strong>FoDi (ours) 8B</strong></td><td>0.65M</td><td><strong>86.4</strong></td><td><strong>65.8</strong></td><td><strong>43.3</strong></td><td><strong>76.2</strong></td><td>52.4</td><td><strong>83.7</strong></td><td><strong>63.2</strong></td><td><strong>80.9</strong></td><td><strong>65.6</strong></td><td><strong>68.6</strong></td></tr>
      </tbody>
    </table>
  </div>
  <figcaption class="figure-caption"><strong>Table 1.</strong> Performance comparison on vision-language benchmarks. Best results among diffusion models are <strong>bolded</strong>. All models are evaluated in the highest-performance setting of unmasking the top-1 most confident token. † marks the evaluations of diffusion VLMs performed by us using the official weights and codebases.</figcaption>
</figure>

### Multi-Token Prediction

When $k$ tokens are committed per forward pass instead of one (Figure 3), FoDi not only outperforms the uniform masking baseline in all settings, but on captioning it also loses a smaller share of its single-token performance as $k$ grows (23--24% compared to 32--35% at $k = 4$), while on VQA both models lose 3--4%.
On all benchmarks, the performance of FoDi declines significantly slower than that of SDAR-VL, the prior state of the art.

<figure class="figure d-block text-center">
  <a href="{{ img }}/multi_token.webp"><img src="{{ img }}/multi_token.webp" alt="Two line charts of the average VQA score and the average captions score against one to four tokens unmasked per pass, for Uniform 4B and 8B, FoDi 4B and 8B, and SDAR-VL 4B and 8B. The FoDi lines are the highest in every setting."></a>
  <figcaption class="figure-caption text-left"><strong>Figure 3.</strong> The performance-speed tradeoff of the prior state of the art, uniformly-masked baselines, and FoDi, split across VQA (left) and Captioning (right) tasks. Dashed and solid lines denote models trained with uniform and focused masking respectively.</figcaption>
</figure>

## Captioning Comparisons

The qualitative examples in Figure 4 illustrate that the captions produced by FoDi are indeed more informative, providing more details under the exact same prompt.
In the first example, which depicts an extremely cluttered scene, FoDi mentions significantly more objects and captures fine details, for example by accurately referencing and distinguishing the two screwdrivers on the table in focus.
In the second example, which displays an economic chart, the uniform masking baseline gives a high-level overview of the type of information present, whereas FoDi directly transcribes more of the high-level informative text from the image and goes into fine-grained detail on each bar of the chart.
The remaining two examples show the same trend at the 4B scale, with FoDi providing more concrete details than the uniform masking baseline.

{% comment %}Every literal dollar sign in the captions below sits in its own span, so that KaTeX auto-render cannot pair two of them as math delimiters.{% endcomment %}
<figure class="figure d-block">
  <div class="caption-example border rounded p-3 mb-3">
    <div class="nav nav-pills mb-3" role="tablist">
      <a class="nav-link active" id="caption-scene-tab" data-toggle="pill" href="#caption-scene" role="tab" aria-controls="caption-scene" aria-selected="true">Cluttered scene (8B)</a>
      <a class="nav-link" id="caption-chart-tab" data-toggle="pill" href="#caption-chart" role="tab" aria-controls="caption-chart" aria-selected="false">Economic chart (8B)</a>
      <a class="nav-link" id="caption-shop-tab" data-toggle="pill" href="#caption-shop" role="tab" aria-controls="caption-shop" aria-selected="false">Shopping page (4B)</a>
      <a class="nav-link" id="caption-tax-tab" data-toggle="pill" href="#caption-tax" role="tab" aria-controls="caption-tax" aria-selected="false">Tax survey page (4B)</a>
    </div>
    <div class="tab-content">
      <div class="tab-pane fade show active" id="caption-scene" role="tabpanel" aria-labelledby="caption-scene-tab">
        <a href="{{ img }}/emb_120.jpg"><img src="{{ img }}/emb_120.jpg" alt="A cluttered bicycle workshop seen from above, with a person reaching for a tool on a small metal table."></a>
        <div class="row">
          <div class="col-md">
            <span class="badge mark-blue mb-2">Uniform Masking</span>
            <div class="small">
              <p>The image depicts a cluttered bicycle workshop, viewed from above, with a focus on a small, rectangular metal table in the center. The table is scattered with various tools, including a silver wrench, a pair of pliers with orange handles, a screwdriver, and a black book. A person's right arm, clad in a black short-sleeved shirt, reaches out towards the table, while their left leg, dressed in <mark class="mark-blue">blue jeans and brown</mark> shoes, is partially visible. The floor is covered with black rubber tiles, and to the left of the table, a bicycle tire with a silver rim and black rubber is noticeable. In the background, a larger wooden workbench is cluttered with miscellaneous items, including a roll of paper towels, <mark class="mark-blue">a spray can</mark>, and a blue box. The workshop is filled with additional bicycle parts, tools, and boxes, contributing to the overall sense of organized chaos.</p>
            </div>
          </div>
          <div class="col-md">
            <span class="badge mark-pink mb-2">FoDi (ours)</span>
            <div class="small">
              <p>In this detailed photograph of a cluttered bicycle workshop, a man, identifiable by his right arm, leg, and shoes, is reaching <mark class="mark-pink">for a black tool</mark> on a small, square metal table. The table, <mark class="mark-pink">covered in white spray paint</mark>, holds various tools including a silver wrench, <mark class="mark-pink">two</mark> screwdrivers, <mark class="mark-pink">one with a black and blue handle and the other with a black handle</mark>, and a pair of orange-handled pliers. A black book and a <mark class="mark-pink">yellow-handled tool</mark> are also visible on the table. The man stands on a black rubber mat <mark class="mark-pink">with raised dots</mark>, near a bicycle tire with a silver rim and black rubber. <mark class="mark-pink">The workshop floor is scattered with additional bicycle wheels, a red hose, and a white bucket.</mark> Behind the man is a long wooden bench <mark class="mark-pink">with a white top</mark>, laden with more tools, a roll of paper towels, a blue box, and <mark class="mark-pink">a white box with red paint</mark>. The background features <mark class="mark-pink">a white pegboard wall with hanging tools and clear plastic bins filled with miscellaneous items</mark>, adding to the workshop's busy atmosphere.</p>
            </div>
          </div>
        </div>
      </div>
      <div class="tab-pane fade" id="caption-chart" role="tabpanel" aria-labelledby="caption-chart-tab">
        <a href="{{ img }}/doc_062.jpg"><img src="{{ img }}/doc_062.jpg" alt="A chart of the major changes in projected outlays from 2018 to 2028, with one row per spending category."></a>
        <div class="row">
          <div class="col-md">
            <span class="badge mark-blue mb-2">Uniform Masking</span>
            <div class="small">
              <p>The image is a detailed chart titled “Major Changes in Project Outlays from 2018 to 2028,” sourced from the Congressional Budget Office. The chart is divided into three columns: “Outays,” “Change (Percentage Points),” and “Major Reasons for Change.” The “Outays” column lists five categories: Social Security, Major Health Care Programs, Other Mandatory Spending, Discretionary Spending, and Net Interest. The “Change (Percentage Points)” column shows the difference in percentage points between 2018 and 2028 for each category. The “Major Reasons for Change” column provides explanations for these changes, such as the aging of the population, rising costs of health care, caps on funding, inflation less than GDP growth, and accumulating debt with rising interest rates. The chart uses <mark class="mark-blue">a color scheme of white, black, gray, and dark blue</mark>, with the data presented in a clear, easy-to format.</p>
            </div>
          </div>
          <div class="col-md">
            <span class="badge mark-pink mb-2">FoDi (ours)</span>
            <div class="small">
              <p><mark class="mark-pink">Figure 2-2</mark>: Major Changes in Projected Outlays from 2018 to 2028 This detailed chart illustrates the changes in projected outlays <mark class="mark-pink">as a percentage of gross domestic product (GDP)</mark> from 2018 to 2028. The outlays are categorized into five areas: Social Security, Major Health Care Programs, Other Mandatory Spending, Discretionary Spending, and Net Interest. The chart includes columns for the outlays in 2018 and 2028, the change in percentage points, and the major reasons for each change.</p>
              <ul><li>Social Security: <mark class="mark-pink">The outlay increased from 4.9% in 2018 to 6.0% in 2028, a change of 1.1 percentage points.</mark> The primary reason for this increase is the aging of the population.</li><li>Major Health Care Programs: <mark class="mark-pink">The outlay rose from 5.3% in 2018 to 6.6% in 2028, a change of 1.3 percentage points.</mark> The reasons include the aging of the population and rising costs of health care.</li><li>Other Mandatory Spending: <mark class="mark-pink">The outlay decreased from 2.7% in 2018 to 2.4% in 2028, a change of -0.3 percentage points.</mark> The reasons for this decrease are attributed to factors.</li><li>Discretionary Spending: <mark class="mark-pink">The outlay dropped from 6.4% in 2018 to 5.4% in 2028, a change of -1.0 percentage points.</mark> The reasons include caps on funding and inflation less than GDP growth.</li><li>Net Interest: <mark class="mark-pink">The outlay increased from 1.6% in 2018 to 3.1% in 2028, a change of 1.5 percentage points.</mark> The reasons are accumulating debt and rising interest rates.</li></ul>
              <p>The source of this data is the Congressional Budget Office, and <mark class="mark-pink">GDP stands for gross domestic product. The outlays as a percentage of GDP have been adjusted to exclude the effects of timing shifts. The Major Health Care Programs category includes spending for Medicare (net of premiums and other offsetting receipts), Medicaid, the Children's Health Insurance Program, and outlays to subsidize health insurance purchased through marketplaces established under the Affordable Care Act and related spending.</mark></p>
            </div>
          </div>
        </div>
      </div>
      <div class="tab-pane fade" id="caption-shop" role="tabpanel" aria-labelledby="caption-shop-tab">
        <a href="{{ img }}/ecom_109.jpg"><img src="{{ img }}/ecom_109.jpg" loading="lazy" alt="A screenshot of an online shop's search results for dog toys, with a filter sidebar on the left and four product listings."></a>
        <div class="row">
          <div class="col-md">
            <span class="badge mark-blue mb-2">Uniform Masking</span>
            <div class="small">
              <p>The image depicts a webpage from an online shopping platform, likely Amazon, showcasing a selection of dog toys. At the top of the page, there is a header indicating that 1 to 36 out of 2540 results have been displayed. On the left side of the page, there is a vertical sidebar featuring various filter options. The first section of the sidebar is labeled “Toy Feature,” with several checkboxes for different toy types: squeaky, exercise, teething, crinkle, training, stuffing-free, and outdoor. Below these options, there is a note indicating that 12 more features are available. Further down, there is a section labeled “Brand” with a search bar labeled “Find a brand,” accompanied by additional checkboxes for specific brands: Chewy, ADC Houndstone and Company, All Paws, Aspen Pet, and Bark.</p>
              <p>To the right of the sidebar, the main content area displays four <mark class="mark-blue">images</mark> of dog toys. The first toy is a Chuck It Indoor Ball Dog Toy, priced at <span>$</span>7.48. The second toy is an Outward Hound Tough Skins Durable Squeaky Stuff-Free Dog Toy, priced at <span>$</span>8.99. The third toy is a Cliffordord the Big Red Snuggle Buddy, priced at <span>$</span>13.99. The fourth toy is a Kong Floppy Knots Dog Toy, priced at <span>$</span>7.49.</p>
            </div>
          </div>
          <div class="col-md">
            <span class="badge mark-pink mb-2">FoDi (ours)</span>
            <div class="small">
              <p>This screenshot captures an Amazon search page for dog toys. On the left sidebar, there are various filter options under “Toy Feature,” including squeaky, exercise, teething, crinkle, training, stuffing-free, and outdoor toys, with an additional 12 more options. Below these filters, there's a “Brand” section featuring a search bar labeled “Find a brand.” Listed brands include Chewy, ADC Houndstone and Company, All For Paws, Aspen Pet, and Bark.</p>
              <p>The search results display 36 out of 2540 total results, <mark class="mark-pink">sorted by relevance</mark>. The first item is a Chuck It Indoor Ball Dog Toy, priced at <span>$</span>7.48, <mark class="mark-pink">with a 3.9-star rating from 3,511 reviews. It is marked as a deal for new customers who spend <span>$</span>49 or more and receive a <span>$</span>20 e-gift card. This item offers free 1-3 day delivery on first-time orders over <span>$</span>35 and free 365-day returns. An “Add to Cart” button is visible below the listing.</mark></p>
              <p>The second item is an Outward Hound Tough Skins Durable Squeaky Stuffing-Free <mark class="mark-pink">with Two Layers</mark> Dog Toy <mark class="mark-pink">in Avocado Medium</mark>, priced at <span>$</span>8.99, <mark class="mark-pink">with a 4.4-star rating from 117 reviews. It also has a deal for new customers spending <span>$</span>49 or more and a <span>$</span>20 e-gift card. This toy shares the same delivery and return policies as the Chuck It Indoor Ball Dog Toy.</mark></p>
              <p>The third item is a Clifford the Big Red Snuggle Buddy <mark class="mark-pink">14-inch Plush Dog Toy in Red</mark>, priced at <span>$</span>13.99, <mark class="mark-pink">with a 4.5-star rating from 231 reviews. It includes the same deal and delivery and return policies as the previous toys.</mark></p>
              <p>The fourth item is a Kong Floppy Knots Dog Toy <mark class="mark-pink">Fox Medium/Large version</mark>, priced at <span>$</span>7.49, <mark class="mark-pink">with a 4.4-star rating from 9,276 reviews. It also offers the same deal, delivery and return policies as the other toys.</mark></p>
              <p><mark class="mark-pink">Each product listing features an “Add to Cart” button below it.</mark></p>
            </div>
          </div>
        </div>
      </div>
      <div class="tab-pane fade" id="caption-tax" role="tabpanel" aria-labelledby="caption-tax-tab">
        <a href="{{ img }}/doc_135.jpg"><img src="{{ img }}/doc_135.jpg" loading="lazy" alt="A page of a tax survey report, with two columns of text in the top half and a line graph on a black background in the bottom half."></a>
        <div class="row">
          <div class="col-md">
            <span class="badge mark-blue mb-2">Uniform Masking</span>
            <div class="small">
              <p>The image is a detailed page from a book or magazine, featuring a comprehensive discussion on tax transformation and compliance activities. At the top, there is a white background with black text, and <mark class="mark-blue">a gray box in the upper right corner reads “Tax Transformation.”</mark> The text explains that Deloitte's historical data indicates a significant shift over the past two years, where compliance and reporting work have been moved out of the group tax department to higher levels than previously seen. This change is attributed to a shift in the mindset of tax and finance executives, who now trust external delivery centers for their expertise. Consequently, group tax departments must retain responsibility for governing compliance.</p>
              <p>Below this text, there is a larger section with a black background featuring a line graph <mark class="mark-blue">titled “Many compliance activities are no longer being resourced within the group tax department.”</mark> The graph, labeled Figure 10, shows the percentage of respondents who resourced different compliance activities within the group tax department in 2016 versus 2019 and 2021. <mark class="mark-blue">The y-axis ranges from 15 to 60, and the x-axis marks the years 2016, 2019, and 2021.</mark> The graph includes colored lines representing various compliance activities: <mark class="mark-blue">yellow</mark> for global tax provision, <mark class="mark-blue">green</mark> for transfer pricing documentation, <mark class="mark-blue">teal</mark> for corporate income tax and payments, <mark class="mark-blue">blue</mark> for indirect tax returns and payments, and <mark class="mark-blue">purple</mark> for statutory accounts. The data shows a general decline in internally resourced activities over the years, with the global tax provision line being the most prominent.</p>
            </div>
          </div>
          <div class="col-md">
            <span class="badge mark-pink mb-2">FoDi (ours)</span>
            <div class="small">
              <p>The image is a detailed infographic <mark class="mark-pink">from Deloitte's Tax Transformation Trends Survey</mark>, focusing on tax operations and compliance activities within the group tax department. The top half of the image features two columns of text discussing the shift towards <mark class="mark-pink">more efficient resource allocation models</mark>, supported by Deloitte's historical data over the past two years. This data indicates that compliance and reporting work has been moved out of the group tax department to higher levels. <mark class="mark-pink">For instance, 43% of respondents said group tax was managing much of the workload related to indirect tax returns and payments in 2019, but only 21% reported this in 2021</mark>, reflecting a significant change in mindset among tax and finance executives. As quality of skills and technology improve, external delivery centers are being trusted to manage these workloads, though group tax must still retain responsibility for governing compliance.</p>
              <p>The bottom half of the image features a line graph labeled Figure 10, showing the percentage of respondents who resourced different compliance activities within the group tax department between 2016 and 2021. The graph includes five categories: global tax provision, transfer pricing documentation, corporate income tax and payments, indirect tax returns and payments, and statutory accounts. <mark class="mark-pink">The line for global tax provision shows a significant decline from 58% in 2016 to 25% in 2021. Corporate income tax and payments and indirect tax returns and payments show a decline between 2019 and 2021, from 45% to 20% and 35% to 20%, respectively.</mark> The graph is set against a black background <mark class="mark-pink">with white and yellow text</mark>, and <mark class="mark-pink">a key on the right side explains the color-coded lines</mark>. <mark class="mark-pink">The title “Tax Transformation Trends Survey: Tax Operations in Focus” is displayed at the bottom right corner, along with the number 21.</mark></p>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
  <figcaption class="figure-caption"><strong>Figure 4.</strong> Qualitative comparison of CaptionQA captions produced by uniform masking and FoDi at the 8B and the 4B scale, with both models using the same generic “Describe the image” prompt and the substantial differences between the captions highlighted.</figcaption>
</figure>

## Ablations

**Amplification.**
We ablate the focusing amplifier $\lambda$ by training the 4B models with varying amplification.
The average score on the VQA tasks shows a significant boost over uniform masking and then decays slightly with further increases of $\lambda$, while the captioning performance grows consistently up to $\lambda = 4$.
At $\lambda = 5$, both metrics degrade significantly, which corresponds to the point where the tokens with high VIG scores are masked with a probability close to one.

<details class="mb-3">
  <summary><strong>Table 2.</strong> An ablation study on the amplifier $\lambda$ at the 4B scale.</summary>
  <div class="table-responsive mt-3">
    <table class="results-table">
      <thead>
        <tr><th>Model</th><th>VQA Score</th><th>Captions Score</th><th>All Avg.</th></tr>
      </thead>
      <tbody>
        <tr><td>Uniform Masking 4B</td><td>64.9</td><td>68.2</td><td>65.6</td></tr>
        <tr><td>FoDi 4B $\lambda=1$</td><td><strong>66.4</strong></td><td>72.3</td><td><strong>67.7</strong></td></tr>
        <tr><td>FoDi 4B $\lambda=2$</td><td>66.2</td><td>72.7</td><td>67.6</td></tr>
        <tr><td>FoDi 4B $\lambda=3$</td><td>66.2</td><td>72.8</td><td><strong>67.7</strong></td></tr>
        <tr><td>FoDi 4B $\lambda=4$</td><td>65.8</td><td><strong>73.5</strong></td><td>67.5</td></tr>
        <tr><td>FoDi 4B $\lambda=5$</td><td>64.5</td><td>71.8</td><td>66.1</td></tr>
      </tbody>
    </table>
  </div>
</details>

**Focused Masking Fraction.**
To stabilize the language performance and fluency of the model, we apply complementary masking, where each answer block is duplicated and the second copy is masked with a binary complement mask, to a fraction of the samples in every training batch instead of using focused masking for all of them.
The split of 75% focused and 25% complementary masking provides the best results on both the VQA and the captioning benchmarks, which is the reason we select it for the main FoDi model.

<details class="mb-3">
  <summary><strong>Table 3.</strong> An ablation of the mixture between Focused and Complementary (Comp.) masking, as well as the uniform masking and the fully complementary masking baselines.</summary>
  <div class="table-responsive mt-3">
    <table class="results-table">
      <thead>
        <tr><th>Model</th><th>% Focused</th><th>% Comp.</th><th>VQA Score</th><th>Captions Score</th><th>All Avg.</th></tr>
      </thead>
      <tbody>
        <tr><td>Uniform 4B</td><td>-</td><td>-</td><td>64.9</td><td>68.2</td><td>65.6</td></tr>
        <tr><td>Comp. 4B</td><td>0</td><td>100</td><td>64.7</td><td>67.4</td><td>65.3</td></tr>
        <tr><td>FoDi 4B</td><td>50</td><td>50</td><td>65.5</td><td>69.2</td><td>66.3</td></tr>
        <tr><td>FoDi 4B</td><td>75</td><td>25</td><td><strong>66.4</strong></td><td><strong>72.3</strong></td><td><strong>67.7</strong></td></tr>
        <tr><td>FoDi 4B</td><td>90</td><td>10</td><td>65.2</td><td>71.6</td><td>66.7</td></tr>
      </tbody>
    </table>
  </div>
</details>

**AR-ness.**
As the VIG scores used for focused masking are obtained from an autoregressive model, a natural concern is that FoDi could shift the model towards autoregressive decoding patterns.
To test this, we adopt the local and global autoregressive-ness (AR-ness) metrics introduced by Gong et al., where *local AR-ness* measures how likely the model is to fill the token immediately following the one filled at the previous step, while *global AR-ness* measures how likely it is to fill the leftmost masked position.
As shown in Table 4, FoDi meaningfully affects neither local nor global AR-ness.

<details class="mb-3">
  <summary><strong>Table 4.</strong> Autoregressive-ness metrics for the uniformly-masked baselines and our FoDi models recorded on CaptionQA.</summary>
  <div class="table-responsive mt-3">
    <table class="results-table">
      <thead>
        <tr><th>Model</th><th>Local AR-ness</th><th>Global AR-ness</th></tr>
      </thead>
      <tbody>
        <tr><td>Random Unmasking Order</td><td>0.111</td><td>0.340</td></tr>
        <tr><td>Uniform Masking 4B</td><td>0.454</td><td>0.656</td></tr>
        <tr><td>FoDi 4B</td><td>0.462</td><td>0.648</td></tr>
        <tr><td>Uniform Masking 8B</td><td>0.456</td><td>0.659</td></tr>
        <tr><td>FoDi 8B</td><td>0.467</td><td>0.657</td></tr>
      </tbody>
    </table>
  </div>
</details>

## Citation
Please cite us as following:

```
@misc{agroskin2026focuseddiffusionimprovingdiffusion,
      title={Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking}, 
      author={Alexander Agroskin and Hilde Kühne},
      year={2026},
      eprint={2612.27166},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.27166}, 
}
```

## Acknowledgments

This work was funded by the Federal Ministry of Research, Technology, and Space (BMFTR) under the project XEI, FKZ: 16IS24079A.
The authors gratefully acknowledge the Gauss Centre for Supercomputing e.V. (www.gauss-centre.eu) for providing computing time on the JUPITER Booster at Jülich Supercomputing Centre (JSC) under the project token-compression, and the computing resources provided by the ML Cloud of the Tübingen AI Center.
We thank the International Max Planck Research School for Intelligent Systems (IMPRS-IS) for supporting Alexander Agroskin.
