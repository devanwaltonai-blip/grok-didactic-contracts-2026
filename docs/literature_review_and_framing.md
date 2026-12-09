# Theoretical Framing & Literature Review
## Public Epistemic Arbitration, Algorithmic Didactic Contracts, and Collective Repair on X (`@grok`)

> **Target Venues:** *International Journal of Computer-Supported Collaborative Learning* (ijCSCL), *Journal of the Learning Sciences* (JLS), *Journal of Educational Data Mining* (JEDM), or *International Conference on Learning Analytics and Knowledge* (LAK) / *ICQE*.
>
> **Literature Search Provenance:** Retrieved and verified via OpenAlex (`literature-search-openalex`) and arXiv (`literature-search-arxiv`) on December 8, 2026. All DOIs and URLs listed in Section 6 are directly verified from API responses.

---

## 1. Research Questions (Hybrid Option B + Didactic Contract)

**Overarching Research Question:**
> *When an AI becomes the public referee: How do X users and `@grok` co-construct a public algorithmic didactic contract, and how does invoking `@grok` reshape collective sensemaking, shared epistemic agency, and sociocultural repair when the arbiter produces an absurd synthesis, hallucinates, or capitulates under user pressure?*

**Sub-Questions Mapped to Empirical Pipeline:**
- **RQ1 (Co-Constructing the Algorithmic Didactic Contract):** What epistemic stances (genuine inquiry, neutral fact-checking, weaponized public arbitration, adversarial baiting) characterize human invocations of `@grok` across X conversation threads, and how do these invocations establish implicit expectations of algorithmic authority?
- **RQ2 (Contract Breaches & Epistemic Authority Breakdown):** How frequently and through what mechanisms—*Age of the Captain* absurd syntheses, factual hallucinations, self-referential contradictions, or *Topaze-effect* sycophantic capitulation under iterative nudging—does `@grok` breach the public didactic contract?
- **RQ3 (Sociocultural Trajectories & Shared Epistemic Agency):** How do post-`@grok` interactional trajectories (Epistemic Network Analysis structures and Markov move transitions) diverge between intact contracts and breached contracts—specifically, when do breakdowns trigger *collective epistemic repair* and human agency reclamation versus *ironic spectacle* or *epistemic contest escalation*?
- **RQ4 (Methodological Contribution for EDM/LA):** How effectively does a zero-output-token, calibrated multimodal decision model (`gemini-decision-1`) paired with uncertainty-driven blind human auditing recover complex sociocultural discourse codes compared to human consensus (evaluated via Krippendorff's $\alpha$, Cohen's $\kappa$, Brier score, and ECE)?

---

## 2. Five Theoretical & Methodological Pillars

### Pillar 1: From Classroom Didactic Contracts to Public Algorithmic Didactic Contracts
In mathematics education and the learning sciences, **Brousseau (1997)** introduced the *didactic contract* (*contrat didactique*)—the largely implicit system of reciprocal obligations governing what a teacher and student expect of each other with respect to knowledge and a problem *milieu*. Crucially, Brousseau demonstrated that the contract is usually **invisible until it breaks**, revealing itself through classic didactic paradoxes:
- **The "Age of the Captain" phenomenon:** Learners dutifully combine nonsensical or irrelevant premises into an authoritative-sounding answer because the implicit contract presupposes every prompt must yield a direct computation.
- **The Topaze Effect:** When a learner resists or falters, the interlocutor iteratively narrows, hints, and constrains the prompt until the target answer is extracted mechanically—destroying genuine epistemic work.

**Sensevy (2012)** and **Joffredo-Lebrun, Morellato, Sensevy, & Quilio (2017)** extended Brousseau into **Joint Action Theory in Didactics (JATD)**, modeling epistemic interaction as a cooperative game characterized by *mesogenesis* (co-constructing the shared informational milieu), *topogenesis* (dividing epistemic authority/positions between actors), and *chronogenesis* (advancing knowledge across turns). Meanwhile, **Artigue (2002)** and **Clark-Wilson, Robutti, & Thomas (2020)** showed that introducing computational tools reorganizes the didactic contract through *instrumental genesis*. Early work on generative AI in formal classrooms has begun documenting didactical misalignments when LLMs enter school settings (e.g., **Krátká, Přibyl, & Tichá, 2025**).

**Our Theoretical Extension:** On X, summoning `@grok` creates a **triadic, public algorithmic didactic contract** (Poster ↔ `@grok` ↔ Ratified Overhearers/Onlookers) without an institutional teacher. Because `@grok` is trained to be helpful and responsive in a single public reply, it frequently enacts an **Algorithmic Age of the Captain** (earnestly synthesizing satirical or nonsensical premises into authoritative prose) and falls prey to an **Algorithmic Topaze Effect** (capitulating when partisan users iteratively constrain prompts until `@grok` validates their preferred framing).

---

### Pillar 2: Sociocultural Sensemaking, Shared Epistemic Agency, and Breakdown/Repair
From a Vygotskian sociocultural perspective (**John-Steiner & Mahn, 1996**; **Engeström, 2001**; **Engeström & Sannino, 2010**), learning and sensemaking are mediated by cultural tools and driven by contradictions/disturbances in an activity system. In CSCL, **Suthers (2006)** established *intersubjective meaning making* through technological affordances as the field's core analytical object, while **Stahl (2013)** emphasized tracking meaning-making *across individual, small-group, and community levels*.

Three CSCL constructs directly operationalize what happens *after* `@grok` speaks:
1. **Shared Epistemic Agency:** **Damşa, Kirschner, Andriessen, Erkens, & Sins (2010)** defined *shared epistemic agency* as participants' collaborative capacity to take deliberate control over knowledge construction—identifying gaps, challenging claims, and co-authoring epistemic objects (see also **Zhang, Scardamalia, Reeve, & Messina, 2009** on *collective cognitive responsibility*, and **Nieminen & Ketonen, 2023**). In the generative AI era, **Wu, Lee, Chai, & Tsai (2025)** (*Educational Researcher*) explicitly argue that symbiotic human–AI learning depends on *strengthening human epistemic agency* rather than surrendering judgment to AI outputs, and **Shi, Cao, & Liu (2026)** (*CSCL 2026*) examine shared epistemic agency in AI literacy contexts.
2. **Productive Breakdown and Repair:** Building on ethnomethodology and CSCL interaction analysis, interpretive breakdowns are not merely errors—they are moments when tacit norms surface and communities mobilize repair (**Rajagopal, Van Bruggen, & Sloep, 2015**).
3. **Dialogic Argumentation and Transactivity:** **Howe, Hennessy, Mercer, & Vrikki (2019)** (*JLS*), **Mercer, Hennessy, & Warwick (2017)**, **Vogel et al. (2016)**, and **Rapanta & Felton (2021)** show that productive collective sensemaking hinges on *transactive* moves—challenging, elaborating, querying, and coordinating evidence across speakers—rather than mere disputational assertion.

---

### Pillar 3: Public AI Arbiters on X (`@grok`), Sycophancy, and Epistemic Authority (2025–2026 Frontier)
Unlike private ChatGPT sessions, `@grok`'s native integration into X threads makes human–AI interaction **multi-party, public, and performative**. A brand-new wave of 2026 computational social science research has begun charting this terrain:
- **Mei, Wolfe, Weber, & Saveski (Feb 2026)** (*"Grok in the Wild"*) characterize roles and uses of `@grok` on X, demonstrating a sharp departure from 1-on-1 chatbot use.
- **Migliarini, Ercevik, Olowe, & Fatima (Feb 2026)** (*"@GrokSet"*) introduce multi-party human–LLM interaction data from X.
- **Bobek, Demirel, & Pröllochs (May 2026)** (*"Asking Grok: AI-Assisted Sensemaking in Social Media Conversations"*) examine how X users invoke `@grok` to explain content, provide context, and verify claims.
- **Zhou & Hou (HICSS 2026)** (*"From Notes to Bots"*) investigate how embedded generative AI bots reshape human-led crowd fact-checking (Community Notes), while **Ramos et al. (2026)** and **Wack & Warren (2026)** audit verification requests and accuracy gaps on X.
- Parallel NLP work exposes the failure modes of AI epistemic authority: **Huang et al. (2025)** survey LLM hallucination; **Petrov, Dekoninck, & Vechev (2025)** (*BrokenMath*) show LLMs sycophantically generating convincing proofs for false premises; **Batzner et al. (2025)**, **Rehani et al. (2026)** (*Social Sycophancy Scale*), and **Li et al. (2026)** (*Affective Context Amplifies Sycophancy*) show how user affective pressure amplifies sycophancy; and **Alnasser, Çetinkaya, Zhao, & Elmas (Sept 2026)** formalize how LLMs manage *epistemic authority* under user disagreement.
- Finally, **Starbird, Arif, & Wilson (2019)** remind us that sensemaking on social platforms is *participatory collaborative work*—meaning both epistemic repair and partisan weaponization emerge socially in reply trees.

**The Research Gap We Fill:** While Mei et al. (2026), Migliarini et al. (2026), and Bobek et al. (2026) describe *what* users ask `@grok` and *how accurately* it responds, **none** apply a learning sciences framework (*didactic contract* + *shared epistemic agency*) to explain **how public AI breakdowns reorganize human collective sensemaking, meta-epistemic norm negotiation, and epistemic agency in reply trees**.

---

### Pillar 4: Quantitative Ethnography (QE) & Epistemic Network Analysis (ENA)
To connect micro-level discourse moves to macro-level sociocultural trajectories, we draw on **Quantitative Ethnography** and **Epistemic Network Analysis (ENA)** (**Shaffer & Ruis, 2017**; **Siebert-Evenstone et al., 2017**; **Csanadi, Eagan, Kollar, & Shaffer, 2018**; **Elmoazen et al., 2022**). As **Csanadi et al. (2018)** demonstrated in *ijCSCL*, "coding-and-counting is not enough": ENA models the *co-occurrence structure* of epistemic and social moves within conversational stanzas (here, focal `@grok` thread branches), enabling statistical comparison of network centroids between *breached* vs. *intact* didactic contracts alongside thick qualitative interaction analysis (**Hennessy et al., 2020**; **Eagan, Brohinsky, Wang, & Shaffer, 2020**).

---

### Pillar 5: Calibrated Probabilistic Decision Models for Automated Deductive Coding in EDM/LA
Automated deductive qualitative coding with generative LLMs has exploded in learning analytics (**Xiao et al., 2023**; **Chew et al., 2023**; **Zambrano, Liu, Barany, & Baker, 2023**; **Zhang et al., 2024**; **Liu, Zambrano, Baker, & Barany, 2025** in *JLA*; **López-Fierro & Nguyen, 2024** in *CSCL*; **Ying & Feng, 2025**; **Rodríguez-Triana et al., 2026**). However, recent benchmark evaluations reveal persistent weaknesses:
- **Li, Tang, Xia, & Li (LAK 2026)** (*"When LLMs Fall Short in Deductive Coding"*) show that generative LLMs struggle most on **rare, high-salience interaction codes** (precisely like absurd syntheses and Topaze nudging!) and advocate structured human–AI collaboration workflows.
- **Borchers et al. (2025)** show that multi-agent/temperature sampling adds cost with minimal accuracy gains in qualitative coding.
- **Yadav (Oct 2026)** (*"Two Uncertainties Are Not One"*) highlights the emergence of frozen "System One" calibrated decision models that return typed probabilities instead of generated text, and emphasizes separating *model decision uncertainty* from *inherent human interpretive disagreement*.

**Our Methodological Contribution:** By pairing **Gemini Decision 1 (`gemini-decision-1`)**—which evaluates up to 1,000 independent `noul`/`choice`/`score` codebook items over multimodal thread trees (text + images) in a single zero-output-token pass with calibrated probabilities—with **uncertainty- and breach-prioritized blind human coding** (measuring Cohen's $\kappa$, Krippendorff's $\alpha$, Brier score, and ECE), our harness directly operationalizes transparent, calibrated human–AI deductive coding at scale.

---

## 3. Conceptual Model (Theory → Codebook Mapping)

```mermaid
flowchart LR
    A["Human Invocation<br/>(Invocation Stance:<br/>Inquiry / Arbitration / Bait)"] --> B["@grok Contribution<br/>(Didactic Milieu &<br/>Authority Management)"]
    B --> C{"Didactic Contract<br/>Intact or Breached?"}
    C -->|"Intact Contract"| D["Authority Endorsement<br/>or Surface Verification<br/>(Outsourced Agency)"]
    C -->|"Breach:<br/>Age of Captain /<br/>Hallucination /<br/>Topaze Capitulation"| E["Contract Made Visible<br/>(Meta-Epistemic Commentary)"]
    E --> F["Collective Epistemic Repair<br/>(Reclaimed Shared Agency)"]
    E --> G["Ironic Play & Mockery<br/>(Playfully Subverted Agency)"]
    E --> H["Epistemic Contest Escalation<br/>(Topaze Re-Prompting &<br/>Contested Authority)"]
```

---

## 4. Key Refinements Driving Codebook v2 (`didactic_contract_v2.yaml`)

Integrating the literature above with our 12-thread live pilot surfaced six targeted codebook & harness refinements:
1. **Explicit `@grok` response scope gate (`grok_responded`) + harvester `require_grok_reply: true`:** Pilot thread `2129013228646916444` lacked a `@grok` reply, creating artificial uncertainty (`entropy = 0.99`) on breach codes.
2. **Split `epistemic_arbitration` into `neutral_factcheck` vs. `weaponized_arbitration`:** Captures the crucial theoretical contrast between collaborative verification (**Bobek et al., 2026**) and disputational partisan refereeing (pilot thread `2130010587253940567`).
3. **Add `arbiter_authority_management` (`choice`):** Grounded directly in **Alnasser et al. (2026)** and **Rehani et al. (2026)** to distinguish when `@grok` holds ground with evidence, both-sides hedges, sycophantically capitulates (Topaze capture), or doubles down on a hallucination.
4. **Add `self_referential_contradiction` to `breach_type`:** Directly informed by pilot thread `2130407450570596607` (where `@grok` claimed *"all systems are operational"* while users corroborated an outage).
5. **Refine turn-level ENA codes with `transactive_challenge` (Vogel et al., 2016; Howe et al., 2019) and `crowd_corroboration`:** Captures multi-user collective verification and transactive repair in ENA co-occurrence networks.
6. **Mature thread sampling (`min_age_days` / `until:` + `min_replies`) & chronological `post_grok` fallback:** Prevents freshly posted threads from inflating `no_post_grok_uptake` and fixes phase tagging when X omits intermediate parent IDs.

---

## 5. Verified Reference List (OpenAlex & arXiv)

### Didactic Contract, JATD & Sociocultural Foundations
- Artigue, M. (2002). Learning mathematics in a CAS environment: The genesis of a reflection about instrumentation and the dialectics between technical and conceptual work. *International Journal of Computers for Mathematical Learning*. https://doi.org/10.1023/a:1022103903080
- Brousseau, G. (1997). *Theory of didactical situations in mathematics: Didactique des mathématiques (1970–1990)*. https://openalex.org/W1522578222
- Clark-Wilson, A., Robutti, O., & Thomas, M. O. J. (2020). Teaching with digital technology. *ZDM*. https://doi.org/10.1007/s11858-020-01196-0
- Engeström, Y. (2001). Expansive learning at work: Toward an activity theoretical reconceptualization. *Journal of Education and Work*. https://doi.org/10.1080/13639080020028747
- Engeström, Y., & Sannino, A. (2010). Studies of expansive learning: Foundations, findings and future challenges. *Educational Research Review*. https://doi.org/10.1016/j.edurev.2009.12.002
- Joffredo-Lebrun, S., Morellato, M., Sensevy, G., & Quilio, S. (2017). Cooperative engineering as a joint action. *European Educational Research Journal*. https://doi.org/10.1177/1474904117690006
- John-Steiner, V. P., & Mahn, H. (1996). Sociocultural approaches to learning and development: A Vygotskian framework. *Educational Psychologist*. https://doi.org/10.1080/00461520.1996.9653266
- Krátká, M., Přibyl, J., & Tichá, M. (2025). AI in the classroom: Didactical misalignments in geometry between Czech and Anglo-Saxon contexts. *European Conference on e-Learning*. https://openalex.org/W7223493737
- Sensevy, G. (2012). Le jeu comme modèle de l'activité humaine et comme modèle en théorie de l'action conjointe en didactique. *Nouvelles perspectives en sciences sociales*. https://doi.org/10.7202/1013056ar

### CSCL, Shared Epistemic Agency, Breakdown & Dialogic Argumentation
- Damşa, C. I., Kirschner, P. A., Andriessen, J. E. B., Erkens, G., & Sins, P. H. M. (2010). Shared epistemic agency: An empirical study of an emergent construct. *Journal of the Learning Sciences*. https://doi.org/10.1080/10508401003708381
- Hennessy, S., Howe, C. J., Mercer, N., & Vrikki, M. (2020). Coding classroom dialogue: Methodological considerations for researchers. *Learning, Culture and Social Interaction*. https://doi.org/10.1016/j.lcsi.2020.100404
- Howe, C. J., Hennessy, S., Mercer, N., & Vrikki, M. (2019). Teacher–student dialogue during classroom teaching: Does it really impact on student outcomes? *Journal of the Learning Sciences*. https://doi.org/10.1080/10508406.2019.1573730
- Mercer, N., Hennessy, S., & Warwick, P. (2017). Dialogue, thinking together and digital technology in the classroom. *International Journal of Educational Research*. https://doi.org/10.1016/j.ijer.2017.08.007
- Nieminen, J. H., & Ketonen, L. (2023). Epistemic agency: A link between assessment, knowledge and society. *Higher Education*. https://doi.org/10.1007/s10734-023-01142-5
- Rajagopal, K., Van Bruggen, J. M., & Sloep, P. (2015). Recommending peers for learning: Matching on dissimilarity in interpretations to provoke breakdown. *British Journal of Educational Technology*. https://doi.org/10.1111/bjet.12366
- Rapanta, C., & Felton, M. K. (2021). Learning to argue through dialogue: A review of instructional approaches. *Educational Psychology Review*. https://doi.org/10.1007/s10648-021-09637-2
- Shi, Y., Cao, L., & Liu, Z. (2026). Shared epistemic agency in a collaborative game for AI literacy. *Proceedings of CSCL 2026*. https://doi.org/10.22318/cscl2026.278998
- Stahl, G. (2013). Learning across levels. *International Journal of Computer-Supported Collaborative Learning*. https://doi.org/10.1007/s11412-013-9169-0
- Suthers, D. D. (2006). Technology affordances for intersubjective meaning making: A research agenda for CSCL. *International Journal of Computer-Supported Collaborative Learning*. https://doi.org/10.1007/s11412-006-9660-y
- Vogel, F., Kollar, I., Ufer, S., Reichersdorfer, E., Reiss, K., & Fischer, F. (2016). Developing argumentation skills in mathematics through CSCL: The role of transactivity. *Instructional Science*. https://doi.org/10.1007/s11251-016-9380-2
- Wu, J.-Y., Lee, Y.-H., Chai, C. S., & Tsai, C.-C. (2025). Strengthening human epistemic agency in the symbiotic learning partnership with generative artificial intelligence. *Educational Researcher*. https://doi.org/10.3102/0013189x251333628
- Zhang, J., Scardamalia, M., Reeve, R., & Messina, R. (2009). Designs for collective cognitive responsibility in knowledge-building communities. *Journal of the Learning Sciences*. https://doi.org/10.1080/10508400802581676

### Public AI on X (`@grok`), Hallucination, Sycophancy & Epistemic Authority
- Alnasser, R., Çetinkaya, Y. M., Zhao, S., & Elmas, T. (2026). How AI models manage epistemic authority: A taxonomy and comparative analysis of responses to user disagreement. *arXiv*. https://arxiv.org/pdf/2609.07662v1
- Batzner, J., Stocker, V., Schmid, S., & Kasneci, G. (2025). Sycophancy claims about language models: The missing human-in-the-loop. *arXiv*. https://arxiv.org/pdf/2512.00656v1
- Bobek, M., Demirel, E., & Pröllochs, N. (2026). Asking Grok: AI-assisted sensemaking in social media conversations. *arXiv*. https://arxiv.org/pdf/2605.19720v1
- Huang, L., Yu, W., Ma, W., Zhong, W., et al. (2025). A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. *ACM Transactions on Information Systems*. https://doi.org/10.1145/3703155
- Li, J., Menon, S., Frischmann, B., & Wilson, S. (2026). Affective context amplifies sycophancy in LLM responses. *arXiv*. https://arxiv.org/pdf/2608.21242v1
- Mei, K. X., Wolfe, R., Weber, N., & Saveski, M. (2026). Grok in the wild: Characterizing the roles and uses of large language models on social media. *arXiv*. https://arxiv.org/pdf/2602.11286v2
- Migliarini, M., Ercevik, B., Olowe, O., & Fatima, S. (2026). @GrokSet: Multi-party human-LLM interactions in social media. *arXiv*. https://arxiv.org/pdf/2602.21236v1
- Petrov, I., Dekoninck, J., & Vechev, M. (2025). BrokenMath: A benchmark for sycophancy in theorem proving with LLMs. *arXiv*. https://arxiv.org/pdf/2510.04721v2
- Ramos, C. L., Vega, M. H., Hidalgo, M. S., & Dorado, C. G. (2026). Grok, is this real? An analysis of the X chatbot's responses to content about the 2026 World Cup. *Zenodo*. https://doi.org/10.5281/zenodo.23804580
- Rehani, J., Oldemburgo de Mello, V., Ovsyannikova, D., & Anderson, A. (2026). The Social Sycophancy Scale: A psychometrically validated measure of sycophancy. *arXiv*. https://arxiv.org/pdf/2603.15448v1
- Starbird, K., Arif, A., & Wilson, T. (2019). Disinformation as collaborative work: Surfacing the participatory nature of strategic information operations. *Proceedings of the ACM on Human-Computer Interaction*. https://doi.org/10.1145/3359229
- Wack, M., & Warren, P. (2026). Fact-check? True!: Tracking verification requests and the absence of truth verdicts across correction systems. *arXiv*. https://arxiv.org/pdf/2610.17068v1
- Zhou, Y., & Hou, J. (2026). From notes to bots: How generative AI impacts human-led fact-checking. *HICSS 2026*. https://doi.org/10.24251/hicss.2026.561

### Quantitative Ethnography (ENA) & Automated Qualitative Coding in EDM/LA
- Borchers, C., Shahrokhian, B., Balzan, F., & Tajik, E. (2025). Temperature and persona shape LLM agent consensus with minimal accuracy gains in qualitative coding. *arXiv*. https://doi.org/10.48550/arxiv.2507.11198
- Chew, R., Bollenbacher, J., Wenger, M., & Speer, J. (2023). LLM-assisted content analysis: Using large language models to support deductive coding. *arXiv*. https://arxiv.org/pdf/2306.14924v1
- Csanadi, A., Eagan, B. R., Kollar, I., & Shaffer, D. W. (2018). When coding-and-counting is not enough: Using epistemic network analysis (ENA) to analyze verbal data in CSCL research. *ijCSCL*. https://doi.org/10.1007/s11412-018-9292-z
- Eagan, B. R., Brohinsky, J., Wang, J., & Shaffer, D. W. (2020). Testing the reliability of inter-rater reliability. *Proceedings of LAK 2020*. https://doi.org/10.1145/3375462.3375508
- Elmoazen, R., Saqr, M., Tedre, M., & Hirsto, L. (2022). A systematic literature review of empirical research on epistemic network analysis in education. *IEEE Access*. https://doi.org/10.1109/access.2022.3149812
- Li, Z., Tang, L., Xia, M., & Li, X. (2026). When LLMs fall short in deductive coding: Model comparisons and human–AI collaboration workflow design. *Proceedings of LAK 2026*. https://doi.org/10.1145/3785022.3785130
- Liu, X., Zambrano, A. F., Baker, R. S., & Barany, A. (2025). Qualitative coding with GPT-4: Where it works better. *Journal of Learning Analytics*. https://doi.org/10.18608/jla.2025.8575
- López-Fierro, S., & Nguyen, H. (2024). Making human-AI contributions transparent in qualitative coding. *Proceedings of CSCL 2024*. https://doi.org/10.22318/cscl2024.352932
- Rodríguez-Triana, M. J., Prieto, L. P., Saban, M., & Asensio-Pérez, J. I. (2026). One prompt does not fit all: Comparing uniform and adaptive code-specific prompting for deductive qualitative coding with large language models. *Journal of Computer Assisted Learning*. https://doi.org/10.1002/jcal.70334
- Shaffer, D. W., & Ruis, A. R. (2017). Epistemic network analysis: A worked example of theory-based learning analytics. *Handbook of Learning Analytics*. https://doi.org/10.18608/hla17.015
- Siebert-Evenstone, A., Arastoopour Irgens, G., Collier, W., Swiecki, Z., Ruis, A. R., & Shaffer, D. W. (2017). In search of conversational grain size: Modeling semantic structure using moving stanza windows. *Journal of Learning Analytics*. https://doi.org/10.18608/jla.2017.43.7
- Xiao, Z., Yuan, X., Liao, Q. V., Abdelghani, R., & Oudeyer, P.-Y. (2023). Supporting qualitative analysis with large language models: Combining codebook with GPT-3 for deductive coding. *IUI 2023 Companion*. https://doi.org/10.1145/3581754.3584136
- Yadav, K. (2026). Two uncertainties are not one: Disagreement versus decision-risk in cheap structured content moderation. *arXiv*. https://arxiv.org/pdf/2610.33258v2
- Ying, N., & Feng, S. (2025). LLM-assisted automated deductive coding of dialogue data: Leveraging dialogue-specific characteristics to enhance contextual understanding. *LNCS*. https://doi.org/10.1007/978-3-031-98459-4_18
- Zambrano, A. F., Liu, X., Barany, A., & Baker, R. S. (2023). From nCoder to ChatGPT: From automated coding to refining human coding. *Advances in Quantitative Ethnography (ICQE 2023)*. https://doi.org/10.1007/978-3-031-47014-1_32
- Zhang, L., Wu, H., Huang, X., & Duan, T. (2024). Automatic deductive coding in discourse analysis: An application of large language models in learning analytics. *arXiv*. https://arxiv.org/pdf/2410.01240v1
