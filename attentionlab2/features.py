"""Речник на признаците и конструктите – пренесен от вариант 1 без промяна.

Имената на колоните и групирането им са дефиниции, а не изчисления: взети са от
`attentionlab/features/text.py`, `temporal.py`, `image.py` и `pipeline.py`
(вариант 1, запис f5f07cd). Стойностите на признаците се четат готови от
`analysis_frame.parquet`; във вариант 2 те не се пресмятат наново.
"""
from __future__ import annotations

import pyarrow.parquet as pq

FORMAT_FEATURES = ["f_format_links", "f_format_photos", "f_format_videos", "f_format_albums"]

TEXT_FEATURE_GROUPS = {
    "load": ["t_chars", "t_words", "t_avg_word_len", "t_avg_sent_len", "t_long_word_share",
             "t_type_token_ratio", "t_lix", "t_comma_density", "t_subordination"],
    "difficulty": ["t_numeric_density", "t_proper_density", "t_rare_lemma_share"],
    "въпросна рамка": ["t_has_question", "t_question_word"],
    "подмамване": ["t_deictic", "t_curiosity_lexicon", "t_second_person", "t_imperative",
                   "t_superlative", "t_ellipsis", "t_has_number", "t_curiosity_index"],
    "affect": ["t_positive", "t_negative", "t_valence", "t_abs_valence", "t_arousal",
               "t_negation", "t_intensifier"],
    "salience": ["t_upper_share", "t_all_caps_words", "t_exclamations", "t_emoji_count",
                 "t_media_marker", "t_attribution", "t_quote_marks", "t_punct_density"],
}
TEMPORAL_FEATURE_GROUPS = {
    "circadian": ["t_hour_sin", "t_hour_cos", "t_dow_sin", "t_dow_cos", "t_is_weekend"],
    "competition": ["t_outlet_load_24h", "t_platform_load_1h", "t_since_prev_post_h", "t_burst_position"],
}
IMAGE_FEATURE_GROUPS = {
    "perceptual": ["i_brightness", "i_contrast", "i_saturation", "i_colorfulness",
                   "i_edge_density", "i_warm_ratio", "i_aspect_ratio"],
}

ALL_TEXT = [f for g in TEXT_FEATURE_GROUPS.values() for f in g]
ALL_TEMPORAL = [f for g in TEMPORAL_FEATURE_GROUPS.values() for f in g]
ALL_IMAGE = [f for g in IMAGE_FEATURE_GROUPS.values() for f in g]

# Реда на признаците е този на вариант 1 (формат, текст, време, образ).
ALL_FEATURES = FORMAT_FEATURES + ALL_TEXT + ALL_TEMPORAL + ALL_IMAGE

# Разрезът по модалности (E2) – в реда на вариант 1.
MODALITY_GROUPS = {
    "текст": ALL_TEXT,
    "изображение": ALL_IMAGE,
    "метаданни/време": ALL_TEMPORAL,
    "формат": FORMAT_FEATURES,
}

# Седемте теоретични конструкта и добавената група „когнитивна трудност“;
# положителността и негативността са отделни индекси, както във вариант 1.
CONSTRUCT_INDICES = {
    "когнитивно натоварване": TEXT_FEATURE_GROUPS["load"],
    "когнитивна трудност": TEXT_FEATURE_GROUPS["difficulty"],
    "въпросна рамка": ["t_has_question", "t_question_word"],
    "подмамване": ["t_deictic", "t_curiosity_lexicon", "t_second_person", "t_imperative",
                   "t_superlative", "t_ellipsis"],
    "негативност": ["t_negative"],
    "положителност": ["t_positive"],
    "емоционална възбуда": ["t_arousal"],
    "забележимост": TEXT_FEATURE_GROUPS["salience"],
    "визуална изпъкналост": IMAGE_FEATURE_GROUPS["perceptual"],
}

# Сигналите в E4 (афект + въпросна рамка + подмамване), в реда на вариант 1.
AFFECT_FEATURES = TEXT_FEATURE_GROUPS["affect"]
CURIOSITY_FEATURES = TEXT_FEATURE_GROUPS["въпросна рамка"] + TEXT_FEATURE_GROUPS["подмамване"]

TARGET = "y_age_adjusted"
TIMEZONE = "Europe/Sofia"


def feature_columns(frame_path) -> tuple[list[str], list[str]]:
    """Признаците, годни за моделиране: без константните и изцяло празните.

    Същото правило като `_select_feature_columns` във вариант 1, приложено върху
    цялата основна таблица. Чете се от статистиките на parquet файла (минимум,
    максимум, брой липсващи), без да се зареждат данните.
    """
    pf = pq.ParquetFile(frame_path)
    names = pf.schema_arrow.names
    md = pf.metadata
    usable, dropped = [], []
    for col in ALL_FEATURES:
        if col not in names:
            continue
        j = names.index(col)
        lo, hi, valid, known = None, None, 0, True
        for g in range(md.num_row_groups):
            c = md.row_group(g).column(j)
            st = c.statistics
            if st is None or not st.has_min_max and (st.null_count != c.num_values):
                known = False
                break
            n_valid = c.num_values - (st.null_count or 0)
            valid += n_valid
            if n_valid and st.has_min_max:
                lo = st.min if lo is None else min(lo, st.min)
                hi = st.max if hi is None else max(hi, st.max)
        if not known:   # няма статистики – признакът се проверява от данните
            col_data = pf.read(columns=[col]).column(0).to_pandas()
            valid, lo, hi = int(col_data.notna().sum()), col_data.min(), col_data.max()
        (usable if valid > 0 and lo != hi else dropped).append(col)
    return usable, dropped
