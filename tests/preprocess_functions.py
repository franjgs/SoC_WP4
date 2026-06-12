import re
import numpy as np

import pandas as pd


def replace_chars(text: str, replacements: dict) -> str:
    """Replace letters with rare coding to real letters.

    Args:
        text (str): Text where to replace characters.
        replacements (dict): Dictionary with replacements.

    Returns:
        str: Replaced text.
    """
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def clean_title(row: pd.DataFrame) -> str:
    """Remove text between parentheses and brackets due to being part of use_case_id or use_case_name.

    Args:
        row (pd.DataFrame): Dataframe row where to perform the cleaning operations.

    Returns:
        str: Clean name for titulo_investigacion.
    """
    title = row["titulo_investigacion"]
    case_id = row["use_case_id"]
    case_name = row["use_case_name"]

    if pd.isna(title) or pd.isna(case_id) or pd.isna(case_name):
        return title

    # Finds text between parentheses and brackets
    matches = re.findall(r"\[(.*?)\]", title) + re.findall(r"\((.*?)\)", title)

    for match in matches:
        if match in case_id or match in case_name:
            title = title.replace(f"[{match}]", "").replace(f"({match})", "")

    return title.strip()


def update_use_case(row: pd.DataFrame) -> pd.DataFrame:
    """Removes use_case_id from titulo_investigacion and fills use_case_id when empty.

    Args:
        row (pd.DataFrame): Dataframe row where to perform the operations.

    Returns:
        pd.DataFrame: Updated dataframe row.
    """
    if pd.isna(row["use_case_id"]):
        # Find string between brackets
        inicio = row["titulo_investigacion"].find("[")
        fin = row["titulo_investigacion"].find("]")
        if inicio != -1 and fin != -1:
            # Obtener la cadena a eliminar y actualizar case_use_id
            cadena_eliminar = row["titulo_investigacion"][inicio : fin + 1]
            # row['use_case_id'] = '[' + cadena_eliminar[1:-1].split(',')[0] + ']'
            row["use_case_id"] = cadena_eliminar[1:-1].split(",")[0]
            # Eliminar la cadena del título de investigación
            row["titulo_investigacion"] = (
                row["titulo_investigacion"]
                .replace(cadena_eliminar, "")
                .strip()
            )
    return row


def verificar_contenido(row: pd.DataFrame) -> bool:
    """Check if use case name exists in investigation title or alert name.

    Args:
        row (pd.DataFrame): A single row of a DataFrame.

    Returns:
        bool: True if "use_case_name" is found in "titulo_investigacion" or
        "alert_name", otherwise False.
    """
    use_case = (
        str(row["use_case_name"]).lower()
        if pd.notnull(row["use_case_name"])
        else ""
    )
    titulo = (
        str(row["titulo_investigacion"]).lower()
        if pd.notnull(row["titulo_investigacion"])
        else ""
    )
    alert = (
        str(row["alert_name"]).lower() if pd.notnull(row["alert_name"]) else ""
    )
    return (use_case in titulo) or (use_case in alert)


def func_preprocessing(
    df_alarms: pd.DataFrame,
    feats2lower: list = [],
    projects2drop: list = [],
    drop_titulo: list = [],
    dict_action_str: dict = None,
    dict_srccountry: dict = None,
    get_top: int = None,
) -> pd.DataFrame:
    """Data preprocess function by UC3M.

    This function processes and normalizes an input dataset of alarms by
    cleaning and transforming specific columns, filtering data, and applying
    normalization rules.

    Args:
        df_alarms (pd.DataFrame): Original dataset of alarms to be preprocessed.
        feats2lower (list, optional): List of column names to convert their
            string values to lowercase. Defaults to an empty list.
        projects2drop (list, optional): List of project names to exclude from
            the dataset. Defaults to an empty list.
        drop_titulo (list, optional): List of substrings. Rows containing these
            substrings in the "titulo_investigacion" column will be excluded.
            Defaults to an empty list.
        dict_action_str (dict, optional): Dictionary for standardizing values
            in the "action_str" column. Keys represent the original values,
            and values represent their replacements. Defaults to None.
        dict_srccountry (dict, optional): Dictionary for normalizing country
            names in "srccountry" and "dstcountry" columns. Keys represent the
            original values, and values represent their replacements.
            Defaults to None.
        get_top (int, optional): Number of top projects to retain based on the
            frequency of occurrences in the "proyecto" column. If None, all
            projects are kept. Defaults to None.

    Returns:
        pd.DataFrame: Preprocessed dataset with cleaned and normalized columns.
    """
    # -- LOWERCASE
    for col in feats2lower:
        df_alarms[col] = df_alarms[col].str.lower()

    # -- fuente : removing prefixes
    # df_alarms['fuente'] = df_alarms['fuente'].str.removeprefix('ALERTS:')
    # df_alarms['fuente'] = df_alarms['fuente'].str.removeprefix('ALERTAS:')
    df_alarms.loc[
        df_alarms["fuente"].str.startswith("alertas:", na=False), "fuente"
    ] = df_alarms["fuente"].str.replace("^alertas:", "alerts:", regex=True)

    df_alarms["fuente"] = df_alarms["fuente"].fillna("")

    # -- description: remove prefix (contained in use_case_id, e.g. [GMV_GL00013]) and initial whitespaces
    df_alarms["description"] = (
        df_alarms["description"].str.split(pat="]").str[-1].str.strip()
    )

    # -- url_str:
    df_alarms["url_str"] = df_alarms["url_str"].fillna("")

    # -- user_case_name:
    # Applies function to each file
    df_alarms["use_case_in_others"] = df_alarms.apply(
        verificar_contenido, axis=1
    )
    # Replaces value based on condition, including missing values and and NaN
    df_alarms.loc[
        (df_alarms["use_case_id"] == "gmv_gl00440")
        & (
            df_alarms["use_case_name"].isna()
            | (df_alarms["use_case_name"] == "")
        ),
        "use_case_name",
    ] = "anomalies-new device on the system"
    df_alarms.loc[
        (df_alarms["use_case_id"] == "hoh_sp00003")
        & (
            df_alarms["use_case_name"].isna()
            | (df_alarms["use_case_name"] == "")
        ),
        "use_case_name",
    ] = "intrusions - ftp anonymous login attempt"
    df_alarms.loc[
        (df_alarms["use_case_id"] == "jac_sp00001")
        & (
            df_alarms["use_case_name"].isna()
            | (df_alarms["use_case_name"] == "")
        ),
        "use_case_name",
    ] = "anomalies - possible compromised account"
    df_alarms.loc[
        (df_alarms["use_case_id"] == "ken_gl00028")
        & (
            df_alarms["use_case_name"].isna()
            | (df_alarms["use_case_name"] == "")
        ),
        "use_case_name",
    ] = "malware - malware detection"
    df_alarms.loc[
        (df_alarms["use_case_id"] == "ken_gl00029")
        & (
            df_alarms["use_case_name"].isna()
            | (df_alarms["use_case_name"] == "")
        ),
        "use_case_name",
    ] = "malware - multiple malware detection same host"
    df_alarms.loc[
        (df_alarms["use_case_id"] == "ono_sp00035")
        & (
            df_alarms["use_case_name"].isna()
            | (df_alarms["use_case_name"] == "")
        ),
        "use_case_name",
    ] = "lucia - incidents report new ticket with investigation required"

    # -- titulo_investigacion: remove prefix (contained in use_case_id, e.g. [GMV_GL00013]) and initial whitespaces
    # df_alarms['titulo_investigacion']=df_alarms['titulo_investigacion'].str.split(pat="]").str[-1].str.strip()

    replacements = {
        "Ã\x83\\u0083Ã\x82Â±": "ñ",
        "ã\x83\\u0083ã\x82â±": "ñ",  # Marce
        "Ã\x83\\u0083Ã\x82Âº": "u",
        "ã\x83\\u0083ã\x82âº": "u",  # Marce
        "Ã\x83\\u0083Ã\x82Â³": "o",
        "ã\x83\\u0083ã\x82â³": "o",  # Marce
        "Ã\x83\\u0083Ã\x82Â¡": "a",
        "ã\x83\\u0083ã\x82â¡": "a",  # Marce
        "Ã\x83\\u0083Ã\x82\\u0083Ã\x83\\u0083Ã\x82\\u0082Ã\x83\\u0082Ã\x82Â¡": "a",
        "ã\x83\\u0083ã\x82\\u0083ã\x83\\u0083ã\x82\\u0082ã\x83\\u0082ã\x82â¡": "a",
    }

    df_alarms["titulo_investigacion"] = df_alarms[
        "titulo_investigacion"
    ].apply(lambda x: replace_chars(x, replacements))
    df_alarms = df_alarms.apply(update_use_case, axis=1)
    df_alarms["titulo_investigacion"] = df_alarms.apply(clean_title, axis=1)
    # df_alarms = df_alarms[~df_alarms['titulo_investigacion'].str.contains('LUCIA|CERT-EU', regex=True)]

    # -- action_str: translate "auditoría correcta"
    df_alarms.loc[
        df_alarms[
            df_alarms["action_str"].fillna("nada").str.contains("correcta")
        ].index,
        "action_str",
    ] = "audit success"
    df_alarms.loc[
        df_alarms[
            df_alarms["action_str"]
            .fillna("nada")
            .str.lower()
            .str.contains("error de audi")
        ].index,
        "action_str",
    ] = "audit failure"

    if dict_action_str is None:

        dict_action_str = {
            "blocked": "block",
            "dropped": "drop",
            "detected": "detect",
            "detection": "detect",
            "denied": "deny",
            "DENIED": "deny",
            "sucesso da auditoria": "audit success",
            "prevented (blocked)": "prevent",
            "user_login": "login",
            "policyedit": "policy",
            "passthrough": "pass",
            "server-rst": "reset-server",
        }

    for key in dict_action_str.keys():
        df_alarms["action_str"] = df_alarms["action_str"].replace(
            key, dict_action_str[key]
        )  # , inplace=True)

    df_alarms["action_str"] = df_alarms["action_str"].replace("none", "")
    df_alarms["action_str"] = df_alarms["action_str"].fillna("")

    # -- srccountry / dstcountry : normalization of values
    if dict_srccountry is None:
        dict_srccountry = {
            "korea, republic of": "korea",
            "united": "united states",
        }

    for key in dict_srccountry.keys():
        df_alarms["srccountry"] = df_alarms["srccountry"].replace(
            key, dict_srccountry[key]
        )  # , inplace=True)
        df_alarms["dstcountry"] = df_alarms["dstcountry"].replace(
            key, dict_srccountry[key]
        )  # , inplace=True)

    df_alarms["srccountry"] = df_alarms["srccountry"].fillna("")
    df_alarms["dstcountry"] = df_alarms["dstcountry"].fillna("")

    # -- protocol_str
    df_alarms["protocol_str"] = df_alarms["protocol_str"].fillna("")

    # -- status_str
    df_alarms["status_str"] = df_alarms["status_str"].fillna("")

    # -- id_str
    df_alarms["id_str"] = df_alarms["id_str"].replace("none", "")
    df_alarms["id_str"] = df_alarms["id_str"].replace("-", "")
    df_alarms["id_str"] = df_alarms["id_str"].fillna("")

    # -- extra_data_str
    dict_extra_data_str = {"anti-malware": "anti malware"}

    for key in dict_extra_data_str.keys():
        df_alarms["extra_data_str"] = df_alarms["extra_data_str"].replace(
            key, dict_extra_data_str[key]
        )  # , inplace=True)

    df_alarms["extra_data_str"] = df_alarms["extra_data_str"].fillna("")

    for text_titulo in drop_titulo:
        df_alarms = df_alarms[
            ~df_alarms["titulo_investigacion"].str.contains(text_titulo)
        ]

    for project in projects2drop:
        df_alarms = df_alarms[df_alarms["proyecto"] != project]

    if get_top is not None:
        project_count = df_alarms["proyecto"].value_counts()

        top_projects = project_count.index.tolist()[0:get_top]

        list_idx = []

        for project in top_projects:
            list_idx += df_alarms.index[
                df_alarms["proyecto"] == project
            ].tolist()

        list_idx.sort()
        df_alarms = df_alarms.loc[list_idx]

    #--------------------------------------------------------------------------
    # NEW-UC3M: Alarms with "Mailbox - " in "titulo_investigacion" are removed
    df_alarms = df_alarms[
        ~df_alarms["titulo_investigacion"]
        .str.contains("Mailbox -", na=False, case=False)
    ]
    #-- End NEW-UC3M ----------------------------------------------------------
        
    df_alarms.reset_index(inplace=True, drop=True)

    return df_alarms



def func_uniform(
        df,
        columns_uni=[],
        col_label_base = "Label",
        mode="majority", 
        weight_operator=False,
        alarms_timestamp_colname = "@timestamp0",
        num_months_uni = 3,
        weight_positive=1
        ):
    """
    Applies label processing to pattern that are identical in the specified 
    columns in a DataFrame and adjusts label weights based on the specified mode.

    Parameters:
    + df (pandas.DataFrame): The DataFrame to process.
    + columns_uni (list, optional): List of column names to apply uniform processing to.
       Defaults to an empty list.
    
    + col_label_base (str, optional): The base name of the label column in the DataFrame. 
       Defaults to "Label".
    + mode (str, optional): The mode of processing for labels. 
       Supported modes are "majority", "single", "last", "weighted_majority" and "dynamic" 
       Defaults to "majority"
    + weight_operator (boolean): If True, labels are weigthed with operator experience
       Defaults to False
    + weight_positive (int, optional): The weight assigned to positive labels. 
        Defaults to 1. Only applied with "weighted_majority" or "dynamic" mode

    In the "dynamic" mode, two columns are added to the dataframe: "OrdinalLabel"
    and "Ambiguous"

    Returns:
    pandas.DataFrame: The processed DataFrame with uniform processing applied 
        to the specified columns and adjusted label weights.
    
    Raises:
    ValueError: If an unsupported mode is provided.

    """
    
    cols_label = df.columns[df.columns.str.startswith(col_label_base)].to_list()
    
    n_labels = len(cols_label)
    
    if isinstance(mode, list)==False:
        mode = [mode for x in range(n_labels)]
    if isinstance(weight_positive, list)==False:
        weight_positive = [weight_positive for x in range(n_labels)]
    
    print("    Uniforming alarms labels in dataframe: {}".format(df.shape))
    
    for count_label, col_label in enumerate(cols_label):
        ordinal_label_colname = "OrdinalLabel" + "%d"%(count_label)
        ambiguous_label_colname = "Ambiguous" + "%d"%(count_label)
        
        #----------------------------------------------------------------------
        # NEW-UC3M: New implementation of the dynamic uniformization
        #----------------------------------------------------------------------
        if mode[count_label] == "dynamic":
            # Process time reference for the last interval           
            ref_dt = df.iloc[-1][alarms_timestamp_colname] - pd.DateOffset(months=num_months_uni)
            mask_post = df[alarms_timestamp_colname] >= ref_dt
            
            # Assign the base values for "OrdinalLabel"
            df[ordinal_label_colname] = df[col_label].map({False: 0, True: 5})
    
            
            # Mark for patterns with at least a row in the last interval
            has_post_by_pattern = ( 
                df.groupby(columns_uni, sort=False)[alarms_timestamp_colname]
                .transform(lambda s: (s >= ref_dt).any())
            )
            
            
            df["__label_eff"] = np.where(
                (ref_dt is not None) & has_post_by_pattern & (~mask_post),
                np.nan,
                df[col_label]
            )
    
            # Counting unique values to detect ambiguous cases
            label_counts = (
                df.groupby(columns_uni)["__label_eff"]
                  .nunique(dropna=True)
                  .reset_index(name="nunique_eff")
            )
    
            ambiguous_features = label_counts[label_counts["nunique_eff"] > 1].drop(columns=["nunique_eff"])
    
            # Mark for ambiguous patterns
            df[ambiguous_label_colname] = (
                df[columns_uni]
                .merge(ambiguous_features, how="left", indicator=True)["_merge"] == "both"
            )
    
            # Working with ambiguous patterns
            df_ambiguous = df.merge(ambiguous_features, on=columns_uni, how="inner")
    
            # Effective ambiguous patterns
            df_amb_eff = df_ambiguous[df_ambiguous["__label_eff"].notna()].copy()
    
            # Counting aggregated values
            pattern_counts_ambiguous = (
                df_amb_eff.groupby(columns_uni)
                          .size()
                          .reset_index(name="PatternCount")
            )
    
            true_counts_ambiguous = (
                df_amb_eff[df_amb_eff["__label_eff"] == True]
                .groupby(columns_uni).size()
                .reset_index(name="TrueCount")
            )
    
            aggregated_counts_ambiguous = (
                pattern_counts_ambiguous.merge(true_counts_ambiguous, on=columns_uni, how="left")
                .fillna({"TrueCount": 0})
            )
            aggregated_counts_ambiguous["TrueCount"] = aggregated_counts_ambiguous["TrueCount"].astype(int)
    
            # IbRatio = (#False / #True) for effective labels
            aggregated_counts_ambiguous["IbRatio"] = (
                (aggregated_counts_ambiguous["PatternCount"] - aggregated_counts_ambiguous["TrueCount"])
                / aggregated_counts_ambiguous["TrueCount"].replace(0, np.nan)
            ).replace([np.inf, -np.inf], np.nan).fillna(np.inf)  # Si no hay True, IbRatio = inf
    
            # Merging
            df = df.merge(ambiguous_features, on=columns_uni, how="left", indicator=True)
    
            # Filtering to assign ordinal labels
            df_ambiguous = df[df["_merge"] == "both"].copy()
            df_ambiguous.sort_values(by=columns_uni + [alarms_timestamp_colname], inplace=True)
    
            # Counting transition ONLY over effective patterns (post-ref if applicable)
            def _count_transitions_eff(s):
                s2 = s.dropna()
                if s2.empty:
                    return 0
                d = s2.astype(int).diff().fillna(0) != 0
                return int(d.sum())
    
            df_ambiguous["transitions"] = (
                df_ambiguous.groupby(columns_uni)["__label_eff"]
                            .transform(_count_transitions_eff)
            )
    
            def _first_eff(s):
                s2 = s.dropna()
                return s2.iloc[0] if not s2.empty else np.nan
    
            first_eff = df_ambiguous.groupby(columns_uni)["__label_eff"].transform(_first_eff)
            
            ib_map = aggregated_counts_ambiguous.set_index(columns_uni)["IbRatio"]
            ib_for_rows = ib_map.reindex(df_ambiguous.set_index(columns_uni).index)
            
            df_ambiguous[ordinal_label_colname] = np.where(
                df_ambiguous["transitions"] == 1,
                np.where(first_eff.astype("float") == 1.0, 1, 4),
                np.where(ib_for_rows < weight_positive[count_label], 3, 2)
            )
    
            df.update(df_ambiguous[[ordinal_label_colname]])
            
            df.drop(columns=["_merge"], inplace=True, errors="ignore")
    
            df[col_label] = np.where(df[ordinal_label_colname] <= 2, False, True)

            # Cleaning auxiliar columns
            for tmp_col in ["__label_eff", "__is_post"]:
                if tmp_col in df.columns:
                    df.drop(columns=[tmp_col], inplace=True)
            #-- End NEW-UC3M --------------------------------------------------
            
        else:     
            # Group by columns
            grouped = df.replace(
                "",np.nan
            ).fillna("fillingNaN").groupby(columns_uni)
                
            for name, group in grouped:
                if group.shape[0] > 1:
                    if mode[count_label] == "last":
                        # For each group, set "col_label" to the value in the last row of that group
                        last_value = group.iloc[-1][col_label]
                        df.loc[group.index, col_label] = last_value
                    elif mode[count_label] == "single":
                        # For each group, set "col_label" to True if a single alarm exists
                        maj_value = group[col_label].mean() >= 0.0
                        df.loc[group.index, col_label] = maj_value                            
                    elif mode[count_label] == "majority":
                        # For each group, set "col_label" by the majority labels
                        if weight_operator:
                            maj_value = (
                                (group[col_label].astype(float)-1)*group["weight"] 
                                 + group[col_label].astype(float)*group["weight"]
                                ).mean() >= 0.0
                        else:
                            maj_value = group[col_label].mean() >= 0.5
                        
                        df.loc[group.index, col_label] = maj_value
                    
                    elif mode[count_label] == "weighted_majority":
                        # As the previous one, but positive labels are weighted 
                        if weight_operator:
                            maj_value = ((group[col_label].astype(float)-1)*group["weight"] 
                                         + weight_positive[count_label]*group[col_label].astype(float)*group["weight"]).mean() >= 0.0
                        else:
                            threshold = 1/weight_positive[count_label]
                            maj_value = group[col_label].mean() >= threshold
                            
                        df.loc[group.index, col_label] = maj_value
                        
                    else:
                        raise TypeError("Unexpected value for 'mode'")
        
        labels = df[col_label]        
        print(
            "      * Label with distribution : False %d / True %d (IR=%.3f)"
            %(
                labels.value_counts()[False],
                labels.value_counts()[True],
                labels.value_counts()[False]/labels.value_counts()[True],
            )
        )
            
    return df
