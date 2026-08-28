"""Build the revised submission documents:
  paper_rev/manuscript_part1.md + part2.md  ->  revision/manuscript_revised.docx
  paper_rev/supplement.md                   ->  revision/supplementary_material.docx
  paper_rev/response.md                     ->  revision/response_to_reviewers.docx

Citations are written as [@key] / [@k1; @k2] in the markdown sources; this
script numbers them by first appearance in the manuscript (supplement reuses
the manuscript numbering, appending any extra keys) and appends a formatted
reference list. The response letter uses author-year text and is converted
as-is.
"""
import os
import re
import sys
import pypandoc

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "paper_rev")
OUTD = os.path.join(ROOT, "majorRevision", "revision")
FIG = os.path.join(ROOT, "figures", "rev")
os.makedirs(OUTD, exist_ok=True)

REFS = {
 # ------------ original manuscript references (order preserved) -------------
 "amasyali2018": "Amasyali K, El-Gohary NM. A review of data-driven building energy consumption prediction studies. Renewable and Sustainable Energy Reviews. 2018;81:1192–1205. doi:10.1016/j.rser.2017.04.095",
 "bourdeau2019": "Bourdeau M, Zhai XQ, Nefzaoui E, Guo X, Chatellier P. Modeling and forecasting building energy consumption: a review of data-driven techniques. Sustainable Cities and Society. 2019;48:101533. doi:10.1016/j.scs.2019.101533",
 "runge2021": "Runge J, Zmeureanu R. A review of deep learning techniques for forecasting energy use in buildings. Energies. 2021;14(3):608. doi:10.3390/en14030608",
 "ahmad2018": "Ahmad T, Chen H, Guo Y, Wang J. A comprehensive overview on the data driven and large scale based approaches for forecasting of building energy demand: a review. Energy and Buildings. 2018;165:301–320. doi:10.1016/j.enbuild.2018.01.017",
 "hyndman2006": "Hyndman RJ, Koehler AB. Another look at measures of forecast accuracy. International Journal of Forecasting. 2006;22(4):679–688. doi:10.1016/j.ijforecast.2006.03.001",
 "murphy1993": "Murphy AH. What is a good forecast? An essay on the nature of goodness in weather forecasting. Weather and Forecasting. 1993;8(2):281–293. doi:10.1175/1520-0434(1993)008<0281:WIAGFA>2.0.CO;2",
 "carriere2019": "Carriere T, Kariniotakis G. An integrated approach for value-oriented energy forecasting and data-driven decision-making: application to renewable energy trading. IEEE Transactions on Smart Grid. 2019;10(6):6933–6944. doi:10.1109/TSG.2019.2914379",
 "kong2019": "Kong W, Dong ZY, Jia Y, Hill DJ, Xu Y, Zhang Y. Short-term residential load forecasting based on LSTM recurrent neural network. IEEE Transactions on Smart Grid. 2019;10(1):841–851. doi:10.1109/TSG.2017.2753802",
 "lim2021tft": "Lim B, Arık SÖ, Loeff N, Pfister T. Temporal fusion transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting. 2021;37(4):1748–1764. doi:10.1016/j.ijforecast.2021.03.012",
 "salinas2020": "Salinas D, Flunkert V, Gasthaus J, Januschowski T. DeepAR: probabilistic forecasting with autoregressive recurrent networks. International Journal of Forecasting. 2020;36(3):1181–1191. doi:10.1016/j.ijforecast.2019.07.001",
 "lim2021survey": "Lim B, Zohren S. Time-series forecasting with deep learning: a survey. Philosophical Transactions of the Royal Society A. 2021;379(2194):20200209. doi:10.1098/rsta.2020.0209",
 "zhang2021review": "Zhang L, Wen J, Li Y, Chen J, Ye Y, Fu Y, Livingood W. A review of machine learning in building load prediction. Applied Energy. 2021;285:116452. doi:10.1016/j.apenergy.2021.116452",
 "hong2020ml": "Hong T, Wang Z, Luo X, Zhang W. State-of-the-art on research and applications of machine learning in the building life cycle. Energy and Buildings. 2020;212:109831. doi:10.1016/j.enbuild.2020.109831",
 "wang2019smartmeter": "Wang Y, Chen Q, Hong T, Kang C. Review of smart meter data analytics: applications, methodologies, and challenges. IEEE Transactions on Smart Grid. 2019;10(3):3125–3148. doi:10.1109/TSG.2018.2818167",
 "hong2016probabilistic": "Hong T, Fan S. Probabilistic electric load forecasting: a tutorial review. International Journal of Forecasting. 2016;32(3):914–938. doi:10.1016/j.ijforecast.2015.11.011",
 "makridakis2020": "Makridakis S, Spiliotis E, Assimakopoulos V. The M4 Competition: 100,000 time series and 61 forecasting methods. International Journal of Forecasting. 2020;36(1):54–74. doi:10.1016/j.ijforecast.2019.04.014",
 "hong2016gefcom": "Hong T, Pinson P, Fan S, Zareipour H, Troccoli A, Hyndman RJ. Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond. International Journal of Forecasting. 2016;32(3):896–913. doi:10.1016/j.ijforecast.2016.02.001",
 "ashrae14": "ASHRAE. Guideline 14-2014: Measurement of Energy, Demand, and Water Savings. Atlanta, GA: American Society of Heating, Refrigerating and Air-Conditioning Engineers; 2014.",
 "gneiting2007": "Gneiting T, Raftery AE. Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association. 2007;102(477):359–378. doi:10.1198/016214506000001437",
 "petropoulos2022": "Petropoulos F, Apiletti D, Assimakopoulos V, et al. Forecasting: theory and practice. International Journal of Forecasting. 2022;38(3):705–871. doi:10.1016/j.ijforecast.2021.11.001",
 "hong2020outlook": "Hong T, Pinson P, Wang Y, Weron R, Yang D, Zareipour H. Energy forecasting: a review and outlook. IEEE Open Access Journal of Power and Energy. 2020;7:376–388. doi:10.1109/OAJPE.2020.3029979",
 "pinson2013": "Pinson P. Wind energy: forecasting challenges for its operational management. Statistical Science. 2013;28(4):564–585. doi:10.1214/13-STS445",
 "zhang2022cost": "Zhang J, Wang Y, Hug G. Cost-oriented load forecasting. Electric Power Systems Research. 2022;205:107723. doi:10.1016/j.epsr.2021.107723",
 "wang2017value": "Wang Y, Wu L. Improving economic values of day-ahead load forecasts to real-time power system operations. IET Generation, Transmission & Distribution. 2017;11(17):4238–4247. doi:10.1049/iet-gtd.2017.0517",
 "wang2019pinball": "Wang Y, Gan D, Sun M, Zhang N, Lu Z, Kang C. Probabilistic individual load forecasting using pinball loss guided LSTM. Applied Energy. 2019;235:10–20. doi:10.1016/j.apenergy.2018.10.078",
 "elmachtoub2022": "Elmachtoub AN, Grigas P. Smart “Predict, then Optimize”. Management Science. 2022;68(1):9–26. doi:10.1287/mnsc.2020.3922",
 "donti2017": "Donti PL, Amos B, Kolter JZ. Task-based end-to-end model learning in stochastic optimization. In: Advances in Neural Information Processing Systems. Vol 30; 2017.",
 "wilder2019": "Wilder B, Dilkina B, Tambe M. Melding the data-decisions pipeline: decision-focused learning for combinatorial optimization. In: Proceedings of the AAAI Conference on Artificial Intelligence. Vol 33; 2019:1658–1665. doi:10.1609/aaai.v33i01.33011658",
 "bertsimas2020": "Bertsimas D, Kallus N. From predictive to prescriptive analytics. Management Science. 2020;66(3):1025–1044. doi:10.1287/mnsc.2018.3253",
 "sang2022": "Sang L, Xu Y, Long H, Hu Q, Sun H. Electricity price prediction for energy storage system arbitrage: a decision-focused approach. IEEE Transactions on Smart Grid. 2022;13(4):2822–2832. doi:10.1109/TSG.2022.3166791",
 "stratigakos2022": "Stratigakos A, Camal S, Michiorri A, Kariniotakis G. Prescriptive trees for integrated forecasting and optimization applied in trading of renewable energy. IEEE Transactions on Power Systems. 2022;37(6):4696–4708. doi:10.1109/TPWRS.2022.3152667",
 "oudalov2007": "Oudalov A, Cherkaoui R, Beguin A. Sizing and optimal operation of battery energy storage system for peak shaving application. In: 2007 IEEE Lausanne Power Tech; 2007:621–625. doi:10.1109/PCT.2007.4538388",
 "barchi2019": "Barchi G, Pierro M, Moser D. Predictive energy control strategy for peak shaving and shifting using BESS and PV generation applied to the retail sector. Electronics. 2019;8(5):526. doi:10.3390/electronics8050526",
 "drgona2020": "Drgoňa J, Arroyo J, Cupeiro Figueroa I, et al. All you need to know about model predictive control for buildings. Annual Reviews in Control. 2020;50:190–232. doi:10.1016/j.arcontrol.2020.09.001",
 "maddalena2020": "Maddalena ET, Lian Y, Jones CN. Data-driven methods for building control—a review and promising future directions. Control Engineering Practice. 2020;95:104211. doi:10.1016/j.conengprac.2019.104211",
 "blum2022": "Blum D, Wang Z, Weyandt C, Kim D, Wetter M, Hong T, Piette MA. Field demonstration and implementation analysis of model predictive control in an office HVAC system. Applied Energy. 2022;318:119104. doi:10.1016/j.apenergy.2022.119104",
 "wei2017": "Wei T, Wang Y, Zhu Q. Deep reinforcement learning for building HVAC control. In: Proceedings of the 54th Annual Design Automation Conference (DAC); 2017:1–6. doi:10.1145/3061639.3062224",
 "zhang2019drl": "Zhang Z, Chong A, Pan Y, Zhang C, Lam KP. Whole building energy model for HVAC optimal control: a practical framework based on deep reinforcement learning. Energy and Buildings. 2019;199:472–490. doi:10.1016/j.enbuild.2019.07.029",
 "mason2019": "Mason K, Grijalva S. A review of reinforcement learning for autonomous building energy management. Computers & Electrical Engineering. 2019;78:300–312. doi:10.1016/j.compeleceng.2019.07.019",
 "vazquez2019": "Vázquez-Canteli JR, Nagy Z. Reinforcement learning for demand response: a review of algorithms and modeling techniques. Applied Energy. 2019;235:1072–1089. doi:10.1016/j.apenergy.2018.11.002",
 "ribeiro2018": "Ribeiro M, Grolinger K, ElYamany HF, Higashino WA, Capretz MAM. Transfer learning with seasonal and trend adjustment for cross-building energy forecasting. Energy and Buildings. 2018;165:352–363. doi:10.1016/j.enbuild.2018.01.034",
 "pinto2022": "Pinto G, Wang Z, Roy A, Hong T, Capozzoli A. Transfer learning for smart buildings: a critical review of algorithms, applications, and future perspectives. Advances in Applied Energy. 2022;5:100084. doi:10.1016/j.adapen.2022.100084",
 "peirelinck2022": "Peirelinck T, Kazmi H, Mbuwir BV, et al. Transfer learning in demand response: a review of algorithms for data-efficient modelling and control. Energy and AI. 2022;7:100126. doi:10.1016/j.egyai.2021.100126",
 "coraci2023": "Coraci D, Brandi S, Hong T, Capozzoli A. Online transfer learning strategy for enhancing the scalability and deployment of deep reinforcement learning control in smart buildings. Applied Energy. 2023;333:120598. doi:10.1016/j.apenergy.2022.120598",
 "das2024": "Das A, Kong W, Sen R, Zhou Y. A decoder-only foundation model for time-series forecasting. In: Proceedings of the 41st International Conference on Machine Learning (ICML); 2024.",
 "ansari2024": "Ansari AF, Stella L, Turkmen C, et al. Chronos: learning the language of time series. Transactions on Machine Learning Research. 2024. arXiv:2403.07815.",
 "lago2021": "Lago J, Marcjasz G, De Schutter B, Weron R. Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. Applied Energy. 2021;293:116983. doi:10.1016/j.apenergy.2021.116983",
 "miller2020bdg2": "Miller C, Kathirgamanathan A, Picchetti B, et al. The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition. Scientific Data. 2020;7:368. doi:10.1038/s41597-020-00712-x",
 "ke2017": "Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree. In: Advances in Neural Information Processing Systems. Vol 30; 2017:3146–3154.",
 "hochreiter1997": "Hochreiter S, Schmidhuber J. Long short-term memory. Neural Computation. 1997;9(8):1735–1780. doi:10.1162/neco.1997.9.8.1735",
 # --------------------------- new references --------------------------------
 "hu2023": "Hu M, Stephen B, Browell J, Haben S, Wallom DCH. Impacts of building load dispersion level on its load forecasting accuracy: data or algorithms? Importance of reliability and interpretability in machine learning. Energy and Buildings. 2023;285:112896. doi:10.1016/j.enbuild.2023.112896",
 "ni2024": "Ni Z, Zhang C, Karlsson M, Gong S. A study of deep learning-based multi-horizon building energy forecasting. Energy and Buildings. 2024;303:113810. doi:10.1016/j.enbuild.2023.113810",
 "chen2025hybrid": "Chen W, Rong F, Lin C. Short-term building electricity load forecasting with a hybrid deep learning method. Energy and Buildings. 2025;330:115342. doi:10.1016/j.enbuild.2025.115342",
 "spencer2025": "Spencer R, Ranathunga S, Boulic M, van Heerden A, Susnjak T. Transfer learning on transformers for building energy consumption forecasting—a comparative study. Energy and Buildings. 2025;336:115632. doi:10.1016/j.enbuild.2025.115632",
 "liu2025buildstg": "Liu Y, Wang Y, Xu P, Xue Y, Chen Y, Zhang D. BuildSTG: a multi-building energy load forecasting method using spatio-temporal graph neural network. Energy and Buildings. 2025;347:116190. doi:10.1016/j.enbuild.2025.116190",
 "zakynthinos2026": "Zakynthinos A, Michalakopoulos V, Sarmas E, Marinakis V. Transfer learning techniques on temporal fusion transformers for short-term building load forecasting under limited data conditions. Energy and Buildings. 2026;354:116935. doi:10.1016/j.enbuild.2025.116935",
 "xia2026": "Xia Z, Wang L, Zhu L, et al. From prediction to decision: a review of multi-dimensional spatiotemporal load forecasting for building and district energy systems. Energy and Buildings. 2026;370:118124. doi:10.1016/j.enbuild.2026.118124",
 "li2024voi": "Li L, Ju Y, Wang Z. Quantifying the impact of building load forecasts on optimizing energy storage systems. Energy and Buildings. 2024;307:113913. doi:10.1016/j.enbuild.2024.113913",
 "langtry2024": "Langtry M, Wichitwechkarn V, Ward R, et al. Impact of data for forecasting on performance of model predictive control in buildings with smart energy storage. Energy and Buildings. 2024;320:114605. doi:10.1016/j.enbuild.2024.114605",
 "stoffel2024": "Stoffel P, Berktold M, Müller D. Real-life data-driven model predictive control for building energy systems comparing different machine learning models. Energy and Buildings. 2024;305:113895. doi:10.1016/j.enbuild.2024.113895",
 "ludolfinger2025": "Ludolfinger U, Hamacher T, Martens M. A comprehensive evaluation of prediction techniques and their influence on model predictive control in smart energy storage systems. Smart Energy. 2025;20:100202. doi:10.1016/j.segy.2025.100202",
 "smets2025": "Smets R, Toubeau J-F, Dolanyi M, Bruninx K, Delarue E. Value-oriented price forecasting for arbitrage strategies of energy storage systems through loss function tuning. Energy. 2025;333:137112. doi:10.1016/j.energy.2025.137112",
 "depoortere2026": "Depoortere J, Kazmi H, Driesen J. Decision-focused learning for optimal PV-battery scheduling. Journal of Energy Storage. 2026;154:121152. doi:10.1016/j.est.2026.121152",
 "zhang2025valueoriented": "Zhang Y, Jia M, Wen H, Bian Y, Shi Y. Toward value-oriented renewable energy forecasting: an iterative learning approach. IEEE Transactions on Smart Grid. 2025;16(2):1962–1974. doi:10.1109/TSG.2024.3503554",
 "wahdany2023": "Wahdany D, Schmitt C, Cremer JL. More than accuracy: end-to-end wind power forecasting that optimises the energy system. Electric Power Systems Research. 2023;221:109384. doi:10.1016/j.epsr.2023.109384",
 "mandi2024": "Mandi J, Kotary J, Berden S, et al. Decision-focused learning: foundations, state of the art, benchmark and future opportunities. Journal of Artificial Intelligence Research. 2024;80:1623–1701. doi:10.1613/jair.1.15320",
 "miller2020gep3": "Miller C, Arjunan P, Kathirgamanathan A, et al. The ASHRAE Great Energy Predictor III competition: overview and results. Science and Technology for the Built Environment. 2020;26(10):1427–1447. doi:10.1080/23744731.2020.1795514",
 "miller2022limits": "Miller C, Picchetti B, Fu C, Pantelic J. Limitations of machine learning for building energy prediction: ASHRAE Great Energy Predictor III Kaggle competition error analysis. Science and Technology for the Built Environment. 2022;28(5):610–627. doi:10.1080/23744731.2022.2067466",
 "emami2023": "Emami P, Sahu A, Graf P. BuildingsBench: a large-scale dataset of 900K buildings and benchmark for short-term load forecasting. In: Advances in Neural Information Processing Systems 36 (NeurIPS Datasets and Benchmarks); 2023. arXiv:2307.00142.",
 "he2021": "He G, Kar S, Mohammadi J, Moutis P, Whitacre JF. Power system dispatch with marginal degradation cost of battery storage. IEEE Transactions on Power Systems. 2021;36(4):3552–3562. doi:10.1109/TPWRS.2020.3048401",
 "schade2024": "Schade C, Egging-Bratseth R. Battery degradation: impact on economic dispatch. Energy Storage. 2024;6(2):e588. doi:10.1002/est2.588",
 "keske2024": "Keske C, Srinivasan A, Sansavini G, Gabrielli P. Optimal economic and environmental arbitrage of grid-scale batteries with a degradation-aware model. Energy Conversion and Management: X. 2024;22:100554. doi:10.1016/j.ecmx.2024.100554",
 "lima2025": "Lima TD, Faria P, Vale Z. Optimizing home energy management systems: a mixed integer linear programming model considering battery cycle degradation. Energy and Buildings. 2025;329:115251. doi:10.1016/j.enbuild.2024.115251",
 "liu2022resolution": "Liu S, Silwal S, Kleissl J. Power and energy constrained battery operating regimes: effect of temporal resolution on peak shaving by battery energy storage systems. Journal of Renewable and Sustainable Energy. 2022;14(1):014101. doi:10.1063/5.0061813",
 "elkholy2022": "Elkholy A, Nafeh AA, Fahmy FH. Impact of time resolution averaging analysis on integrated photovoltaic with office buildings and grid interaction metrics: case study. Energy and Buildings. 2022;257:111818. doi:10.1016/j.enbuild.2021.111818",
 "mclaren2017": "McLaren J, Gagnon P, Zimny-Schmitt D, DeMinco M, Wilson E. Identifying potential markets for behind-the-meter battery energy storage: a survey of U.S. demand charges. Golden, CO: National Renewable Energy Laboratory; 2017. NREL/BR-6A20-68963.",
 "sevlian2018": "Sevlian R, Rajagopal R. A scaling law for short term load forecasting on varying levels of aggregation. International Journal of Electrical Power & Energy Systems. 2018;98:350–361. doi:10.1016/j.ijepes.2017.10.032",
 "shaqour2022": "Shaqour A, Ono T, Hagishima A, Farzaneh H. Electrical demand aggregation effects on the performance of deep learning-based short-term load forecasting of a residential building. Energy and AI. 2022;8:100141. doi:10.1016/j.egyai.2022.100141",
 "leprince2023": "Leprince J, Madsen H, Møller JK, Zeiler W. Hierarchical learning, forecasting coherent spatio-temporal individual and aggregated building loads. Applied Energy. 2023;348:121510. doi:10.1016/j.apenergy.2023.121510",
 "an2025": "An J, Hong T. Multi-objective optimization for optimal placement of shared battery energy storage systems in urban energy communities. Sustainable Cities and Society. 2025;120:106178. doi:10.1016/j.scs.2025.106178",
 "jiang2024": "Jiang Y, Ejenakevwe KA, Wang J, Tang CY, Song L. Development, implementation, and impact analysis of model predictive control-based optimal precooling using smart home thermostats. Energy and Buildings. 2024;303:113790. doi:10.1016/j.enbuild.2023.113790",
 "kang2022": "Kang X, Wang X, An J, Yan D. A novel approach of day-ahead cooling load prediction and optimal control for ice-based thermal energy storage (TES) system in commercial buildings. Energy and Buildings. 2022;275:112478. doi:10.1016/j.enbuild.2022.112478",
 "yang2026": "Yang H-H, Kim J-U. Zero-shot prediction error from a pre-trained transformer model as a building energy diagnostic: a hierarchical framework beyond annual EUI. Buildings. 2026;16(12):2290. doi:10.3390/buildings16122290",
 "moosbrugger2026": "Moosbrugger L, Seiler V, Wohlgenannt P, et al. Load forecasting for households and energy communities: are deep learning models worth the effort? Next Energy. 2026;13:100851. doi:10.1016/j.nxener.2026.100851",
 "langner2024": "Langner F, Wang W, Frahm M, Hagenmeyer V. Model predictive control of distributed energy resources in residential buildings considering forecast uncertainties. Energy and Buildings. 2024;303:113753. doi:10.1016/j.enbuild.2023.113753",
 "wangli2025": "Wang J, Li X. Optimization of machine learning load forecasting models based on building operation characteristics: a case study for office buildings. Energy and Buildings. 2025;346:116233. doi:10.1016/j.enbuild.2025.116233",
}

CITE_RE = re.compile(r"\[(@[A-Za-z0-9_]+(?:\s*;\s*@[A-Za-z0-9_]+)*)\]")


def number_citations(text, order=None):
    """Replace [@a; @b] with [n,m], numbering by first appearance."""
    order = order if order is not None else []

    def repl(mm):
        keys = [k.strip().lstrip("@") for k in mm.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in REFS:
                raise KeyError(f"unknown reference key: {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        # compress consecutive runs (e.g. 1-4)
        nums_sorted = sorted(set(nums))
        parts, i = [], 0
        while i < len(nums_sorted):
            j = i
            while j + 1 < len(nums_sorted) and nums_sorted[j + 1] == nums_sorted[j] + 1:
                j += 1
            parts.append(str(nums_sorted[i]) if i == j
                         else f"{nums_sorted[i]}–{nums_sorted[j]}")
            i = j + 1
        return "[" + ",".join(parts) + "]"

    return CITE_RE.sub(repl, text), order


def reference_section(order):
    lines = ["", "## References", ""]
    for i, k in enumerate(order, 1):
        lines.append(f"{i}. {REFS[k]}")
    return "\n".join(lines)


def convert(md_path, out_docx):
    pypandoc.convert_file(
        md_path, "docx", outputfile=out_docx,
        extra_args=[f"--resource-path={FIG}", "--mathml"],
    )
    print("wrote", out_docx, os.path.getsize(out_docx), "bytes")


def appendix_table():
    import pandas as pd
    s = pd.read_csv(os.path.join(ROOT, "results", "sample_buildings.csv"))
    lines = ["| Site (n buildings) | Building identifiers |", "|---|---|"]
    for site, g in s.groupby("site_id"):
        ids = ", ".join(sorted(g["building_id"]))
        lines.append(f"| {site} ({len(g)}) | {ids} |")
    return "\n".join(lines)


def main():
    # ---- manuscript ----
    parts = []
    for p in ["manuscript_part1.md", "manuscript_part2.md"]:
        with open(os.path.join(SRC, p), encoding="utf-8") as f:
            parts.append(f.read())
    text = "\n\n".join(parts)
    text = text.replace("{{APPENDIX_A_TABLE}}", appendix_table())
    for token in ["{{E4_NUMBERS}}", "{{E5_NUMBERS}}"]:
        if token in text:
            print(f"WARNING: placeholder {token} still present")
    text, order = number_citations(text)
    text += "\n" + reference_section(order)
    full_md = os.path.join(SRC, "manuscript_revised_numbered.md")
    with open(full_md, "w", encoding="utf-8") as f:
        f.write(text)
    convert(full_md, os.path.join(OUTD, "manuscript_revised.docx"))

    # ---- supplement (reuses manuscript numbering, appends extras) ----
    sp = os.path.join(SRC, "supplement.md")
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as f:
            stext = f.read()
        stext, order2 = number_citations(stext, order=list(order))
        extra = order2[len(order):]
        if extra:
            stext += "\n\n## Supplementary references (numbering continues the main text)\n"
            for k in extra:
                stext += f"\n{order2.index(k)+1}. {REFS[k]}"
        smd = os.path.join(SRC, "supplement_numbered.md")
        with open(smd, "w", encoding="utf-8") as f:
            f.write(stext)
        convert(smd, os.path.join(OUTD, "supplementary_material.docx"))

    # ---- response letter (author-year, as-is) ----
    rp = os.path.join(SRC, "response.md")
    if os.path.exists(rp):
        convert(rp, os.path.join(OUTD, "response_to_reviewers.docx"))

    print(f"\nreferences used: {len(order)}")


if __name__ == "__main__":
    main()
