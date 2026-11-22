import argparse
import pandas as pd
import numpy as np
from utils import *
from preprocessing import *
from feature_eng import *
import statsmodels.api as sm
import pickle
from sklearn.metrics import roc_auc_score, roc_curve
from calibration_utils import *
from scipy.stats import rankdata


def main():
    # Getting File paths
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv")
    parser.add_argument("--output_csv")
    args = parser.parse_args()

    # Loading dataset
    print('Loading the dataset', end='/t')
    try:
        df = pd.read_csv(args.input_csv)
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()

    # Columns to be imputed
    drop_cols = ["Unnamed: 0", "eqty_corp_family_tot", "days_rec", "roe", "HQ_city"]
    debt_impute_cols = ["debt_bank_st", "debt_bank_lt", "debt_fin_st", "debt_fin_lt", "AP_st", "AP_lt", "debt_st", "debt_lt"]
    asset_impute_cols = ['asst_intang_fixed','asst_tang_fixed','asst_fixed_fin','asst_current','AR','cash_and_equiv','goodwill']
    income_statement_impute_cols = ["rev_operating", "COGS", "prof_operations", "inc_financing", "exp_financing", "prof_financing", "inc_extraord", "taxes", "profit"]

    cols_to_impute = [*asset_impute_cols, "eqty_tot", "liab_lt", "liab_lt_emp", *debt_impute_cols, *income_statement_impute_cols, "ebitda", "cf_operations",]

    # Loading Imputer Table
    print('Loading the imputer', end='/t')
    try:
        imputer_df = pd.read_csv("../Data/raw_data_imputer.csv")
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()

    # Impute the missing Values
    print('Imputing missing values')
    try:
        df_imputed = missing_value_imputation_raw(df, imputer_df, cols_to_impute)
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    
    # Building Features
    print('Creating features')
    try:
        flag_cols_to_keep = [c for c in df_imputed.columns if "flag" in c]
        features, feature_dict_train = build_features(df_imputed, flag_cols_to_keep)
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()

    # Final Selected Features
    sel_features = [
                'net_loss_flag',
                'account_payables_to_assets',
                'st_debt_share',
                'receivables_to_assets',
                'nonpositive_ebitda_flag',
                'operating_loss_flag',
                'negative_equity_flag',
                'cash_to_assets',
                'equity_to_assets',
                'operating_margin',
                'net_profit_to_assets'
            ]
    
    sel_features_craft_impute = [c for c in sel_features if 'flag' not in c]


    # Imputing Feature Values in case of null
    print('Imputing features')
    try:
        # feature_imputer = pd.read_csv("feature_imputer.csv")
        feature_imputer = pd.read_csv("../Data/feature_imputer.csv")
        features_imp = missing_value_imputation_craft(features, feature_imputer, sel_features_craft_impute, asset_col="log_assets")
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()

    # Prepping for prediction
    identifier_cols = ["id", "stmt_date", "ateco_sector"]
    features_imp = features_imp[identifier_cols + sel_features]
    
    # Loading Saved Model
    print('Loading model')
    try:
        clf = pickle.load(open('../Artifacts/xgb_model.pkl', 'rb'))
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    
    # Predict
    print('Performing inference')
    try:
        scores = pd.DataFrame(clf.predict_proba(features_imp[sel_features])[:,1])
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    
    # # Calibration
    # print("Calibrating Score:")
    # try:
    #     params = load('../Model_scores/beta_params_xgb.json')
    #     a, b, c = params['a'], params['b'], params['c']
    #     def beta_calibrate(p):
    #         p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    #         print('done')
    #         pd_ = 1 / (1 + np.exp(-(c + a * np.log(p) - b * np.log(1 - p))))
    #         print('done 2')
    #         pd_ = np.maximum(FLOOR, pd_)
    #         print('done 3')
    #         r = rankdata(p, method='dense')
    #         ret_val = (FLOOR + (pd_ - FLOOR) * (1 - 1e-9) + 1e-9 * r / r.max())
    #         print('done 4')
    #         return ret_val
    #     scores_cal = beta_calibrate(scores)
    #     print('done 5')
    #     print('SUCCESS')
    # except:
    #     print('FAILED')
    #     raise NotImplementedError()

    # Saving Scores
    print('Saving scores')
    try:
        # pd.Series(pd_cal).to_csv("output.csv", index=False, header=False)
        # pd.DataFrame(scores_cal).to_csv(args.output_csv, index=False)
        pd.DataFrame(scores).to_csv(args.output_csv, index=False)
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    

if __name__ == "__main__":
    main()