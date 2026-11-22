import argparse
import pandas as pd
import numpy as np
from utils import *
from preprocessing import *
from feature_eng import *
import statsmodels.api as sm
import pickle
from sklearn.metrics import roc_auc_score, roc_curve
# from beta_calibration import *


def main():
    # Getting File paths
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv")
    parser.add_argument("--output_csv")
    parser.add_argument("--model")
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
        if args.model == 'logit':
            clf = pickle.load(open('../Artifacts/logit_model.pkl', 'rb'))
        elif args.model == 'gam':
            clf = pickle.load(open('../Artifacts/gam_model.pkl', 'rb'))
        elif args.model == 'xgb':
            clf = pickle.load(open('../Artifacts/xgb_model.pkl', 'rb'))
        else:
            raise NotImplementedError()
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    
    # Predict
    print('Performing inference')
    try:
        if args.model == 'logit':
            scores = clf.predict(sm.add_constant(features_imp[sel_features].astype(float), has_constant='add'))
        elif args.model == 'gam':
            scores = clf.predict_proba(features_imp[sel_features])
        elif args.model == 'xgb':
            scores = clf.predict_proba(features_imp[sel_features])[:,1]
        else:
            raise NotImplementedError()
        
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    
    # # Calibration
    # print("Calibrating Score:")
    # try:
    #     cal_model_path = "beta_calibration.json"
    #     # fit_beta_calibration(scores['y_pred'], scores['y_true'], cal_model_path)       # p_fit = model scores, y_fit = 0/1 defaults
    #     pd_cal = predict_beta_calibration(scores["y_pred"], cal_model_path) # p_new = model scores to calibrate
    #     print('SUCCESS')
    # except:
    #     print('FAILED')
    #     raise NotImplementedError()

    # Saving Scores
    print('Saving scores')
    try:
        # pd.Series(pd_cal).to_csv("output.csv", index=False, header=False)
        pd.DataFrame(scores).to_csv(args.output_csv, index=False)
        print('SUCCESS')
    except:
        print('FAILED')
        raise NotImplementedError()
    

if __name__ == "__main__":
    main()