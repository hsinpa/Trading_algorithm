import pandas as pd
import numpy as np


def analyze_trends_with_score(df, rsi_bullish=58, rsi_bearish=42, adx_threshold=18, lookback=7):
    """
    Analyze market trends using a scoring system and ADX

    Parameters:
    df (pandas.DataFrame): DataFrame with indicator data
    rsi_bullish (float): RSI threshold for bullish signal
    rsi_bearish (float): RSI threshold for bearish signal
    adx_threshold (float): ADX threshold for trend strength
    lookback (int): Lookback period for momentum/oscillation checks

    Returns:
    pandas.DataFrame: DataFrame with trend scores and labels
    """
    df_result = df.copy()

    # Initialize scoring columns
    df_result['bullish_score'] = 0.0
    df_result['bearish_score'] = 0.0

    # -----------------------------
    # Bullish Signals (each worth 1 point)
    # -----------------------------

    # 1. RSI above bullish threshold
    df_result.loc[df_result['rsi'] > rsi_bullish, 'bullish_score'] += 1

    # 2. MACD above signal line
    df_result.loc[df_result['macd'] > df_result['macd_signal'], 'bullish_score'] += 1

    # 3. Bollinger %B above 0.6
    df_result.loc[df_result['bb_percent_b'] > 0.6, 'bullish_score'] += 1

    # 4. OBV rising (over lookback period)
    df_result['obv_diff'] = df_result['obv'] - df_result['obv'].shift(lookback)
    df_result.loc[df_result['obv_diff'] > 0, 'bullish_score'] += 1

    # 5. Price making higher highs (compared to lookback period)
    df_result['price_higher'] = df_result['Close'] > df_result['Close'].shift(lookback)
    df_result.loc[df_result['price_higher'], 'bullish_score'] += 1

    # 6. +DI above -DI
    df_result.loc[df_result['+di'] > df_result['-di'], 'bullish_score'] += 1

    # -----------------------------
    # Bearish Signals (each worth 1 point)
    # -----------------------------

    # 1. RSI below bearish threshold
    df_result.loc[df_result['rsi'] < rsi_bearish, 'bearish_score'] += 1

    # 2. MACD below signal line
    df_result.loc[df_result['macd'] < df_result['macd_signal'], 'bearish_score'] += 1

    # 3. Bollinger %B below 0.4
    df_result.loc[df_result['bb_percent_b'] < 0.4, 'bearish_score'] += 1

    # 4. OBV falling – only count if OBV drop is significant
    # CHANGED: Added a threshold (e.g. -1000) to avoid counting minor OBV fluctuations.
    df_result.loc[df_result['obv_diff'] < -1000, 'bearish_score'] += 1

    # 5. Price making lower lows – require more than a 0.5% drop relative to lookback price
    # CHANGED: Adjusted condition to require a 0.5% drop (0.995 factor)
    df_result['price_lower'] = df_result['Close'] < (df_result['Close'].shift(lookback) * 0.995)
    df_result.loc[df_result['price_lower'], 'bearish_score'] += 1

    # 6. -DI above +DI
    df_result.loc[df_result['-di'] > df_result['+di'], 'bearish_score'] += 1

    # -----------------------------
    # Combine with ADX to determine initial trend
    # -----------------------------

    df_result['trend'] = 'neutral'
    strong_trend_mask = df_result['adx'] >= adx_threshold
    df_result['score_diff'] = df_result['bullish_score'] - df_result['bearish_score']

    # Using thresholds of ±1.0 for initial trend labeling.
    df_result.loc[strong_trend_mask & (df_result['score_diff'] > 1.0), 'trend'] = 'upper'
    df_result.loc[strong_trend_mask & (df_result['score_diff'] < -1.0), 'trend'] = 'lower'

    # Maintain previous trend if conditions are close
    for i in range(1, len(df_result)):
        prev_trend = df_result['trend'].iloc[i - 1]
        current_adx = df_result['adx'].iloc[i]
        score_diff = df_result['score_diff'].iloc[i]

        # More forgiving to maintain an upper trend
        if prev_trend == 'upper' and current_adx >= adx_threshold * 0.8 and score_diff > -1.0:
            df_result.loc[df_result.index[i], 'trend'] = 'upper'
        # More forgiving to maintain a lower trend
        elif prev_trend == 'lower' and current_adx >= adx_threshold * 0.8 and score_diff < 1.0:
            df_result.loc[df_result.index[i], 'trend'] = 'lower'

    # Calculate trend strength (normalized to 0-100)
    max_score = 6  # since we have 6 signals each direction
    df_result['upper_strength'] = df_result['bullish_score'] / max_score * 100
    df_result['lower_strength'] = df_result['bearish_score'] / max_score * 100

    # Mark trend changes
    df_result['trend_change'] = df_result['trend'] != df_result['trend'].shift(1)

    debug_day = 185  # change as needed
    debug_window = 10
    if debug_day < len(df_result):
        start_idx = max(0, debug_day - debug_window)
        end_idx = min(len(df_result), debug_day + debug_window + 1)
        debug_subset = df_result.iloc[start_idx:end_idx]
        print("\n=== DEBUG: Signals and Scores around day {} (±{}) ===".format(debug_day, debug_window))
        print(debug_subset[[
            'Close', 'rsi', 'macd', 'macd_signal', 'bb_percent_b',
            'obv_diff', '+di', '-di', 'adx',
            'bullish_score', 'bearish_score', 'score_diff', 'trend'
        ]])
        print("========================================================\n")

    return df_result


def enforce_min_duration(df, min_days=10):
    """
    Enforce a minimum duration for trend segments by merging segments that are too short.

    This function works in two steps:

    1. It identifies contiguous segments of the same trend in the 'trend' column.
       Each segment is recorded with its start index, end index, trend, and length.

    2. It iteratively merges any segment whose length is below min_days with an adjacent segment.
       If both neighbors exist, the short segment is merged with the neighbor that has the larger length.
       This process repeats until no segment is shorter than min_days (or no further merging is possible).

    Finally, the function updates the DataFrame's 'trend' column and recalculates 'trend_change'.

    Parameters:
    df (pandas.DataFrame): DataFrame that includes a 'trend' column.
    min_days (int): Minimum number of rows required for a contiguous trend segment.

    Returns:
    pandas.DataFrame: Updated DataFrame with merged trend segments.
    """
    df_result = df.copy()

    # Step 1: Identify contiguous segments.
    segments = []
    current_trend = df_result['trend'].iloc[0]
    seg_start = df_result.index[0]
    for idx in df_result.index[1:]:
        if df_result.loc[idx, 'trend'] != current_trend:
            seg_end = df_result.index[df_result.index.get_loc(idx) - 1]
            segments.append({
                'start': seg_start,
                'end': seg_end,
                'trend': current_trend,
                'length': df_result.loc[seg_start:seg_end].shape[0]
            })
            seg_start = idx
            current_trend = df_result.loc[idx, 'trend']
    # Append the final segment.
    segments.append({
        'start': seg_start,
        'end': df_result.index[-1],
        'trend': current_trend,
        'length': df_result.loc[seg_start:df_result.index[-1]].shape[0]
    })

    # Step 2: Merge segments that are too short.
    merged = True
    while merged:
        merged = False
        new_segments = []
        i = 0
        while i < len(segments):
            seg = segments[i]
            if seg['length'] < min_days:
                # If first segment, merge with next.
                if i == 0 and len(segments) > 1:
                    next_seg = segments[i + 1]
                    merged_seg = {
                        'start': seg['start'],
                        'end': next_seg['end'],
                        'trend': next_seg['trend'],
                        'length': seg['length'] + next_seg['length']
                    }
                    new_segments.append(merged_seg)
                    i += 2
                    merged = True
                # If last segment, merge with previous.
                elif i == len(segments) - 1:
                    prev_seg = new_segments[-1]
                    merged_seg = {
                        'start': prev_seg['start'],
                        'end': seg['end'],
                        'trend': prev_seg['trend'],
                        'length': prev_seg['length'] + seg['length']
                    }
                    new_segments[-1] = merged_seg
                    i += 1
                    merged = True
                else:
                    # Has both previous and next segments; choose the one with larger length.
                    prev_seg = new_segments[-1] if new_segments else None
                    next_seg = segments[i + 1]
                    if prev_seg is not None and prev_seg['length'] >= next_seg['length']:
                        # Merge with previous segment.
                        merged_seg = {
                            'start': prev_seg['start'],
                            'end': seg['end'],
                            'trend': prev_seg['trend'],
                            'length': prev_seg['length'] + seg['length']
                        }
                        new_segments[-1] = merged_seg
                        i += 1
                        merged = True
                    else:
                        # Merge with next segment.
                        merged_seg = {
                            'start': seg['start'],
                            'end': next_seg['end'],
                            'trend': next_seg['trend'],
                            'length': seg['length'] + next_seg['length']
                        }
                        new_segments.append(merged_seg)
                        i += 2
                        merged = True
            else:
                new_segments.append(seg)
                i += 1
        segments = new_segments

    # Step 3: Update the trend column in the DataFrame using the merged segments.
    new_trend = df_result['trend'].copy()
    for seg in segments:
        new_trend.loc[seg['start']:seg['end']] = seg['trend']

    df_result['trend'] = new_trend
    df_result['trend_change'] = df_result['trend'] != df_result['trend'].shift(1)
    return df_result

def smooth_trends(df, window=3, adx_threshold=18, preserve_threshold=2.5):
    """
    Apply enhanced smoothing to eliminate noise in trend identification
    while preserving strong directional signals

    Parameters:
    df (pandas.DataFrame): DataFrame with trend analysis
    window (int): Window size for smoothing filter
    adx_threshold (float): ADX threshold for trend strength
    preserve_threshold (float): Score difference needed to preserve isolated trend signals

    Returns:
    pandas.DataFrame: DataFrame with smoothed trends
    """
    df_result = df.copy()

    # Create a series of the trend
    trends = df_result['trend'].copy()

    # First pass: eliminate isolated trend days
    for i in range(1, len(df_result) - 1):
        # If previous and next day have same trend but current day is different,
        # this is likely an anomaly
        if (trends.iloc[i - 1] == trends.iloc[i + 1]) and (trends.iloc[i] != trends.iloc[i - 1]):
            # Check signal strength before changing
            current_trend = trends.iloc[i]

            # Only override if the signal isn't strong
            if current_trend == 'upper':
                score_diff = df_result['bullish_score'].iloc[i] - df_result['bearish_score'].iloc[i]
                if score_diff < preserve_threshold:  # Not a strong signal
                    df_result.loc[df_result.index[i], 'trend'] = trends.iloc[i - 1]
            elif current_trend == 'lower':
                score_diff = df_result['bearish_score'].iloc[i] - df_result['bullish_score'].iloc[i]
                if score_diff < preserve_threshold:  # Not a strong signal
                    df_result.loc[df_result.index[i], 'trend'] = trends.iloc[i - 1]
            else:
                # For neutral, easier to override
                df_result.loc[df_result.index[i], 'trend'] = trends.iloc[i - 1]

    # Update trends after first pass
    trends = df_result['trend'].copy()

    # Second pass: apply a rolling window smoothing with signal strength check
    for i in range(window, len(df_result) - window):
        # Get the window of trends
        window_trends = trends.iloc[i - window:i + window + 1]

        # Count occurrences of each trend in the window
        trend_counts = window_trends.value_counts()

        current_trend = trends.iloc[i]

        # Case 1: If current point is neutral but surrounded by the same trend,
        # convert to that trend for continuity
        if current_trend == 'neutral' and len(trend_counts) > 1:
            # Remove neutral from counts to check if there's a dominant directional trend
            directional_counts = trend_counts.drop('neutral') if 'neutral' in trend_counts.index else trend_counts
            if not directional_counts.empty and directional_counts.iloc[0] > window:
                df_result.loc[df_result.index[i], 'trend'] = directional_counts.index[0]

        # Case 2: If current trend is very minority in the window, consider changing it
        elif current_trend in trend_counts and trend_counts[current_trend] <= 1:
            # Before changing, check if the current signal is strong
            is_strong_signal = False

            if current_trend == 'upper':
                score_diff = df_result['bullish_score'].iloc[i] - df_result['bearish_score'].iloc[i]
                is_strong_signal = score_diff >= 2.5 or df_result['adx'].iloc[i] >= adx_threshold * 1.3
            elif current_trend == 'lower':
                score_diff = df_result['bearish_score'].iloc[i] - df_result['bullish_score'].iloc[i]
                is_strong_signal = score_diff >= 2.5 or df_result['adx'].iloc[i] >= adx_threshold * 1.3

            # Only change if not a strong signal
            if not is_strong_signal:
                # Find most common non-neutral trend if possible
                if 'neutral' in trend_counts.index and trend_counts['neutral'] == trend_counts.max():
                    # If neutral is most common, check for second most common
                    if len(trend_counts) > 1:
                        # Get counts without neutral
                        non_neutral_counts = trend_counts.drop('neutral')
                        if not non_neutral_counts.empty:
                            most_common_trend = non_neutral_counts.idxmax()
                            df_result.loc[df_result.index[i], 'trend'] = most_common_trend
                        else:
                            df_result.loc[df_result.index[i], 'trend'] = 'neutral'
                    else:
                        df_result.loc[df_result.index[i], 'trend'] = 'neutral'
                else:
                    most_common_trend = trend_counts.idxmax()
                    df_result.loc[df_result.index[i], 'trend'] = most_common_trend

    # Recalculate trend changes after smoothing
    df_result['trend_change'] = df_result['trend'] != df_result['trend'].shift(1)

    # Third pass: eliminate short trend segments while respecting signal strength
    min_segment = 4  # Minimum days for a trend segment

    # Find all trend segments
    segments = []
    current_segment = {'trend': df_result['trend'].iloc[0], 'start': 0, 'end': 0}

    for i in range(1, len(df_result)):
        if df_result['trend'].iloc[i] == current_segment['trend']:
            current_segment['end'] = i
        else:
            segments.append(current_segment)
            current_segment = {'trend': df_result['trend'].iloc[i], 'start': i, 'end': i}

    # Add the last segment
    segments.append(current_segment)

    # Process short segments with signal strength awareness
    for i, segment in enumerate(segments):
        segment_length = segment['end'] - segment['start'] + 1

        # If segment is too short
        if segment_length < min_segment:
            segment_trend = segment['trend']

            # Check if this short segment has strong signals that should be preserved
            preserve_segment = False

            if segment_trend == 'upper':
                # Calculate average bullish and bearish scores for the segment
                avg_bull_score = df_result.loc[
                    df_result.index[segment['start']:segment['end'] + 1], 'bullish_score'].mean()
                avg_bear_score = df_result.loc[
                    df_result.index[segment['start']:segment['end'] + 1], 'bearish_score'].mean()
                avg_adx = df_result.loc[df_result.index[segment['start']:segment['end'] + 1], 'adx'].mean()

                # Preserve if strong bullish signals or ADX
                preserve_segment = (avg_bull_score - avg_bear_score > 2.0) or avg_adx > adx_threshold * 1.2

            elif segment_trend == 'lower':
                # Calculate average bullish and bearish scores for the segment
                avg_bull_score = df_result.loc[
                    df_result.index[segment['start']:segment['end'] + 1], 'bullish_score'].mean()
                avg_bear_score = df_result.loc[
                    df_result.index[segment['start']:segment['end'] + 1], 'bearish_score'].mean()
                avg_adx = df_result.loc[df_result.index[segment['start']:segment['end'] + 1], 'adx'].mean()

                # Preserve if strong bearish signals or ADX
                preserve_segment = (avg_bear_score - avg_bull_score > 2.0) or avg_adx > adx_threshold * 1.2

            # If not preserving based on signal strength, try to merge with adjacent segments
            if not preserve_segment:
                if i > 0 and i < len(segments) - 1:
                    prev_segment = segments[i - 1]
                    next_segment = segments[i + 1]

                    # If adjacent segments have the same trend, convert this segment to that trend
                    if prev_segment['trend'] == next_segment['trend']:
                        df_result.loc[df_result.index[segment['start']:segment['end'] + 1], 'trend'] = prev_segment[
                            'trend']
                    # Otherwise prefer to preserve directional trends over neutral
                    elif segment_trend != 'neutral' and (
                            prev_segment['trend'] == 'neutral' or next_segment['trend'] == 'neutral'):
                        # Keep the directional trend
                        pass
                    else:
                        # Prefer neutral for truly ambiguous regions
                        df_result.loc[df_result.index[segment['start']:segment['end'] + 1], 'trend'] = 'neutral'

    # Final recalculation of trend changes
    df_result['trend_change'] = df_result['trend'] != df_result['trend'].shift(1)

    return df_result


def process_trend_changes(df):
    """
    Process trend changes to add start dates and durations

    Parameters:
    df (pandas.DataFrame): DataFrame with trend analysis

    Returns:
    pandas.DataFrame: DataFrame with processed trend changes
    """
    df_result = df.copy()

    # Identify trend start dates
    df_result['trend_start_date'] = None
    df_result['trend_duration'] = 0

    # Get indices where trend changes
    trend_change_indices = df_result[df_result['trend_change']].index

    # Process each trend period
    for i, change_idx in enumerate(trend_change_indices):
        # Set the start date for this trend
        current_trend = df_result.loc[change_idx, 'trend']

        # Find the end of this trend (next change or end of data)
        next_idx = trend_change_indices[i + 1] if i + 1 < len(trend_change_indices) else df_result.index[-1]

        # Set the start date for all days in this trend
        df_result.loc[change_idx:next_idx, 'trend_start_date'] = change_idx

        # Calculate the duration for each day in the trend
        for j in range(df_result.index.get_loc(change_idx), df_result.index.get_loc(next_idx) + 1):
            row_idx = df_result.index[j]
            df_result.loc[row_idx, 'trend_duration'] = j - df_result.index.get_loc(change_idx) + 1

    return df_result

def identify_trend_duration(df):
    """Calculate the duration of each trend period"""

    # Create a new DataFrame to store trend periods
    trend_periods = []

    # Get points where trend changes
    change_points = df[df['trend_change']].index.tolist()

    # Add the last point to close the final trend period
    if len(df) > 0 and df.index[-1] not in change_points:
        change_points.append(df.index[-1])

    # Iterate through the change points to calculate trend durations
    for i in range(len(change_points) - 1):
        start_date = change_points[i]
        end_date = change_points[i + 1]

        # Get the trend type for this period
        trend_type = df.loc[start_date, 'trend']

        # Calculate duration in trading days
        duration_days = len(df.loc[start_date:end_date])

        # Calculate calendar duration (for datetime indices)
        try:
            calendar_days = (end_date - start_date).days
        except:
            calendar_days = None

        # Get strength during the trend period
        if trend_type == 'upper':
            strength = df.loc[start_date:end_date, 'upper_strength'].mean()
        elif trend_type == 'lower':
            strength = df.loc[start_date:end_date, 'lower_strength'].mean()
        else:
            strength = None

        # Price change during the period
        start_price = df.loc[start_date, 'Close']
        end_price = df.loc[end_date, 'Close'] if end_date != df.index[-1] else df.iloc[-1]['Close']
        price_change_pct = ((end_price / start_price) - 1) * 100

        # Store the trend period data
        trend_periods.append({
            'trend_type': trend_type,
            'start_date': start_date,
            'end_date': end_date,
            'trading_days': duration_days,
            'calendar_days': calendar_days,
            'strength': strength,
            'price_change_pct': price_change_pct
        })

    # Convert to DataFrame for easier analysis
    trend_df = pd.DataFrame(trend_periods)

    # Sort by start date
    if not trend_df.empty:
        trend_df = trend_df.sort_values('start_date')

    return trend_df
