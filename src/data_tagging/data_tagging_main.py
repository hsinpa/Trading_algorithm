from src.data_tagging.tech_indicator_algorithm import preprocess_data
from src.data_tagging.trand_identification_algroithm import process_trend_changes, smooth_trends, enforce_min_duration, \
    analyze_trends_with_score, identify_trend_duration
from src.data_tagging.trend_visualization import visualize_trends
from src.data_tagging.xlsx_reader import XLSXReader
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


class DataTaggingMain:

    def __init__(self):
        self._xlsx = XLSXReader()

    def analysize_file(self, file_path: str):
        # Prepare data
        pd_columns_data = self._xlsx.read(file_path=file_path, xlsx_page=0, columns_name=[
            '開盤價', '最高價', '最低價', '收盤價', '成交量'
        ])

        new_df = pd_columns_data.copy()

        new_df = new_df.rename(columns={
            "開盤價": "Open",
            "最高價": "High",
            "最低價": "Low",
            "收盤價": "Close",
            "成交量": "Volume",
        })

        analyzed_df = self.analyze_market_trends(new_df, adx_threshold=20, min_trend_duration=5, smooth_window=4)

        # Calculate trend durations and characteristics
        trend_periods = identify_trend_duration(analyzed_df)

        # Print trend duration summary
        print("\nTrend Duration Analysis:")
        print(trend_periods[['trend_type', 'start_date', 'end_date', 'trading_days', 'price_change_pct']])

        # Calculate average duration by trend type
        print("\nAverage Duration by Trend Type (Trading Days):")
        print(trend_periods.groupby('trend_type')['trading_days'].mean())

        # Calculate average price change by trend type
        print("\nAverage Price Change % by Trend Type:")
        print(trend_periods.groupby('trend_type')['price_change_pct'].mean())

        # Print summary
        print("\nTrend Summary:")
        print(f"Days in upper trend: {(analyzed_df['trend'] == 'upper').sum()}")
        print(f"Days in lower trend: {(analyzed_df['trend'] == 'lower').sum()}")
        print(f"Days in neutral: {(analyzed_df['trend'] == 'neutral').sum()}")

        # Visualize results
        fig = visualize_trends(analyzed_df)
        plt.show()

    def analyze_market_trends(self, df, adx_threshold=18, min_trend_duration=5, smooth_window=3):
        # Make adx_threshold available globally for other functions
        """
        Main function to analyze market trends using the scoring approach

        Parameters:
        df (pandas.DataFrame): DataFrame with OHLCV data
        adx_threshold (float): ADX threshold for trend strength
        min_trend_duration (int): Minimum duration for valid trends
        smooth_window (int): Window size for trend smoothing

        Returns:
        pandas.DataFrame: DataFrame with trend analysis
        """
        # Calculate indicators
        df = preprocess_data(df)

        # # Analyze trends with scoring system
        df = analyze_trends_with_score(df, adx_threshold=adx_threshold)
        #
        # # Enforce minimum trend duration
        df = enforce_min_duration(df, min_days=min_trend_duration)

        # Identify the contiguous segments in df_final
        segments = []
        seg_start = df.index[0]
        current_trend = df['trend'].iloc[0]
        for idx in df.index[1:]:
            if df.loc[idx, 'trend'] != current_trend:
                seg_end = df.index[df.index.get_loc(idx) - 1]
                segments.append((seg_start, seg_end, current_trend))
                seg_start = idx
                current_trend = df.loc[idx, 'trend']
        segments.append((seg_start, df.index[-1], current_trend))

        # Print them out
        print("\nSegments after enforce_min_duration:")
        for seg in segments:
            print(seg, df.loc[seg[0]:seg[1]].shape[0], "days")

        # # Apply smoothing to reduce noise
        df = smooth_trends(df, window=smooth_window)

        # Process trend changes
        df = process_trend_changes(df)

        return df
if __name__ == '__main__':
    data_tagging_main = DataTaggingMain()
    data_tagging_main.analysize_file('../../assets/data_tagging/範例K線圖.xlsx')