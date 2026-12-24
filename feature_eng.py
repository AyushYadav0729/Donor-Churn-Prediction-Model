import pandas as pd
import numpy as np

def donation_trend(amounts):
    if len(amounts) <= 3:
        return 0
    x = np.arange(len(amounts))
    slope = np.polyfit(x, amounts, 1)[0]
    return slope 

def create_features(df, snapshot_dates, training=True):

    all_snapshots = []

    for snapshot in snapshot_dates:

        past_df = df[df["DonationDate"] < snapshot]

        total_donated = past_df.groupby('DonorID')['Amount'].sum()
        donation_count = past_df.groupby('DonorID').size()
        avg_donation = past_df.groupby('DonorID')['Amount'].mean()
        last_donation = past_df.groupby('DonorID')['DonationDate'].max()
        campaign_count = past_df.groupby('DonorID')['CampaignType'].nunique()
        first_donation = past_df.groupby('DonorID')['DonationDate'].min()

        years_active = (
            (snapshot - first_donation).dt.days / 365
        ).clip(lower=0.01)

        frequency = donation_count / years_active
        recency = (snapshot - last_donation).dt.days

        avg_gap = (
            past_df.groupby('DonorID')['DonationDate']
            .apply(lambda x : x.sort_values().diff().dt.days.mean())
        )

        recent_df = past_df[
        past_df["DonationDate"] >= snapshot - pd.Timedelta(days=365)
        ]
        recent_donation_count = recent_df.groupby("DonorID").size()

        donation_trend_feature = (
            past_df.groupby("DonorID")["Amount"].apply(donation_trend)
        )
        
        volunteer_count = (past_df.groupby("DonorID")["Volunteer"].sum())
        recent_volunteer = (recent_df.groupby("DonorID")["Volunteer"].max())

        donor_features = pd.DataFrame({
            'TotalDonated' : total_donated,
            'DonationCount': donation_count,
            'AvgDonation' : avg_donation,
            'Recency' : recency,
            'CampaignCount': campaign_count,
            'YearsActive': years_active,
            'Frequency': frequency ,
            'AvgDonationGapDays' : avg_gap,
            'RecentDonationCount': recent_donation_count,
            'DonationTrend' : donation_trend_feature,
            'VolunteerCount' : volunteer_count,
            'RecentVol' : recent_volunteer
        })

        donor_features["AvgDonationGapDays"] = donor_features["AvgDonationGapDays"].fillna(0)
        donor_features["RecentDonationCount"] = donor_features["RecentDonationCount"].fillna(0)
        donor_features["VolunteerCount"] = donor_features["VolunteerCount"].fillna(0)
        donor_features["RecentVol"] = donor_features["RecentVol"].fillna(0)

        if training:
            future_df = df[(df['DonationDate'] >= snapshot) & 
                (df['DonationDate'] < snapshot + pd.Timedelta(days=365))]

            future_donors = set(future_df['DonorID'])
            donor_features['Churn'] = (~donor_features.index.isin(future_donors)).astype(int)

        all_snapshots.append(donor_features)
        
    final_dataset = pd.concat(all_snapshots)
    final_dataset = final_dataset.reset_index()

    return final_dataset