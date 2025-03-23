import itertools
from operator import itemgetter
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np


def visualize_trends(df, title='Market Trend Analysis', start_date=None, end_date=None):
    """Visualize identified market trends"""
    # Filter data by date if specified
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]

    # Prepare trend start date markers for visualization
    upper_starts = df[df['trend_change'] & (df['trend'] == 'upper')].index
    lower_starts = df[df['trend_change'] & (df['trend'] == 'lower')].index
    neutral_starts = df[df['trend_change'] & (df['trend'] == 'neutral')].index

    # Create figure with subplots
    fig = plt.figure(figsize=(16, 14))
    gs = plt.GridSpec(4, 1, height_ratios=[3, 1, 1, 1])

    # 1. Price chart with trends highlighted
    ax1 = fig.add_subplot(gs[0])

    # Plot price
    ax1.plot(df['Close'], color='black', linewidth=1.5, label='Close Price')

    # Plot Bollinger Bands
    ax1.plot(df['bb_upper'], color='gray', linestyle='--', alpha=0.6, label='Upper BB')
    ax1.plot(df['bb_middle'], color='blue', alpha=0.4, label='Middle BB')
    ax1.plot(df['bb_lower'], color='gray', linestyle='--', alpha=0.6, label='Lower BB')

    # Highlight trend regions with improved colors
    # Unify swing and neutral to the same color
    trend_colors = {
        'upper': (0, 0.5, 0, 0.3),  # Green with alpha
        'lower': (0.85, 0, 0, 0.3),  # Red with alpha
        'neutral': (0.8, 0.8, 0.8, 0.15)  # Light gray with alpha
    }

    # Create a continuous color fill for each trend region
    for trend_type in ['upper', 'lower', 'neutral']:
        mask = df['trend'] == trend_type
        if mask.any():
            # Create segments of continuous trend regions
            mask_indices = np.where(mask)[0]
            for k, g in itertools.groupby(enumerate(mask_indices), lambda ix: ix[0] - ix[1]):
                segment = list(map(itemgetter(1), g))
                if len(segment) > 0:
                    start_idx = df.index[segment[0]]
                    end_idx = df.index[segment[-1]]
                    # Fill each segment separately to ensure proper rendering
                    ax1.axvspan(start_idx, end_idx, color=trend_colors[trend_type], alpha=0.7)

            # Add to legend only once
            ax1.axvspan(df.index[0], df.index[0], color=trend_colors[trend_type], alpha=0.7,
                        label=f'{trend_type.capitalize()} Trend')

    # Mark trend start dates with vertical lines
    for dates, color, label in [
        (upper_starts, 'green', 'Upper Trend Start'),
        (lower_starts, 'red', 'Lower Trend Start'),
        (neutral_starts, 'gray', 'Neutral Period Start')
    ]:
        for date in dates:
            # Make lines more prominent with thicker width and higher alpha
            ax1.axvline(x=date, color=color, linestyle='-', linewidth=3, alpha=0.8)

        # Add only one line to legend for each trend type
        if len(dates) > 0:
            ax1.axvline(x=df.index[0], color=color, linestyle='-', linewidth=3, alpha=0.0, label=label)

    # Add trend labels at the top of the chart
    for trend_type, color in [('upper', 'green'), ('lower', 'red')]:
        trend_periods = []
        current_period = None

        # Find continuous periods of the same trend
        for i, row in df.iterrows():
            if row['trend'] == trend_type and current_period is None:
                current_period = {'start': i, 'end': i}
            elif row['trend'] == trend_type and current_period is not None:
                current_period['end'] = i
            elif row['trend'] != trend_type and current_period is not None:
                trend_periods.append(current_period)
                current_period = None

        # Add the last period if it exists
        if current_period is not None:
            trend_periods.append(current_period)

        # Add a text label for each trend period
        for period in trend_periods:
            if period['end'] > period['start']:  # Only label periods of meaningful length
                mid_point = df.index[df.index.get_loc(period['start']) +
                                     (df.index.get_loc(period['end']) - df.index.get_loc(period['start'])) // 2]
                y_pos = df['High'].max() * 1.01

                # Add text label for the trend
                ax1.annotate(f"{trend_type.upper()}",
                             xy=(mid_point, y_pos),
                             xytext=(0, 5),  # Small vertical offset
                             textcoords='offset points',
                             ha='center', va='bottom',
                             fontsize=12, fontweight='bold',
                             color=color,
                             bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=color, alpha=0.7))

    # Add swing highs and lows if available
    # Identify swing highs and lows using simple detection
    window = 5

    for i in range(window, len(df) - window):
        # Swing high - current high is higher than surrounding window
        if all(df['High'].iloc[i] > df['High'].iloc[i - j] for j in range(1, window + 1)) and \
                all(df['High'].iloc[i] > df['High'].iloc[i + j] for j in range(1, window + 1)):
            ax1.scatter(df.index[i], df['High'].iloc[i], color='red', marker='^', s=80, alpha=0.6)

        # Swing low - current low is lower than surrounding window
        if all(df['Low'].iloc[i] < df['Low'].iloc[i - j] for j in range(1, window + 1)) and \
                all(df['Low'].iloc[i] < df['Low'].iloc[i + j] for j in range(1, window + 1)):
            ax1.scatter(df.index[i], df['Low'].iloc[i], color='green', marker='v', s=80, alpha=0.6)

    ax1.set_title(f"{title}\nPrice Chart with Trend Analysis", fontsize=14)
    ax1.set_ylabel('Price', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    # 2. ADX and Directional Indicators
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(df.index, df['adx'], color='black', linewidth=1.5, label='ADX')
    ax2.plot(df.index, df['+di'], color='green', linewidth=1.5, label='+DI')
    ax2.plot(df.index, df['-di'], color='red', linewidth=1.5, label='-DI')

    # Add horizontal line at ADX threshold
    ax2.axhline(y=20, color='gray', linestyle='--', alpha=0.5, label='ADX Threshold')

    ax2.set_ylabel('ADX / DI', fontsize=12)
    ax2.set_ylim(0, 60)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')

    # 3. Trend scores
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.plot(df.index, df['bullish_score'], color='green', linewidth=1.5, label='Bullish Score')
    ax3.plot(df.index, df['bearish_score'], color='red', linewidth=1.5, label='Bearish Score')

    ax3.set_ylabel('Score', fontsize=12)
    ax3.set_ylim(0, 6)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper left')

    # 4. RSI
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.plot(df.index, df['rsi'], color='purple', linewidth=1.5, label='RSI')
    ax4.axhline(y=70, color='red', linestyle='--', alpha=0.5)
    ax4.axhline(y=50, color='black', linestyle='-', alpha=0.2)
    ax4.axhline(y=30, color='green', linestyle='--', alpha=0.5)

    # Fill RSI based on values
    ax4.fill_between(df.index, df['rsi'], 70, where=(df['rsi'] >= 70), color='red', alpha=0.3)
    ax4.fill_between(df.index, df['rsi'], 30, where=(df['rsi'] <= 30), color='green', alpha=0.3)

    ax4.set_ylabel('RSI', fontsize=12)
    ax4.set_ylim(0, 100)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc='upper left')

    # Format x-axis for better readability
    for ax in [ax1, ax2, ax3, ax4]:
        if hasattr(df.index, 'date'):  # For datetime indices
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    return fig