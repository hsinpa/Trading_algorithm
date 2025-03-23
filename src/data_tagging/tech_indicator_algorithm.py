import numpy as np


def calculate_macd(df, fast_period=12, slow_period=26, signal_period=9):
    """Calculate MACD (Moving Average Convergence Divergence)"""
    df_result = df.copy()

    # Calculate fast and slow EMAs
    df_result['ema_fast'] = df_result['Close'].ewm(span=fast_period, adjust=False).mean()
    df_result['ema_slow'] = df_result['Close'].ewm(span=slow_period, adjust=False).mean()

    # Calculate MACD line and signal line
    df_result['macd'] = df_result['ema_fast'] - df_result['ema_slow']
    df_result['macd_signal'] = df_result['macd'].ewm(span=signal_period, adjust=False).mean()
    df_result['macd_hist'] = df_result['macd'] - df_result['macd_signal']

    return df_result


def calculate_bollinger_bands(df, window=20, num_std=2):
    """Calculate Bollinger Bands"""
    df_result = df.copy()

    # Calculate middle band (simple moving average)
    df_result['bb_middle'] = df_result['Close'].rolling(window=window).mean()

    # Calculate standard deviation
    df_result['bb_std'] = df_result['Close'].rolling(window=window).std()

    # Calculate upper and lower bands
    df_result['bb_upper'] = df_result['bb_middle'] + (df_result['bb_std'] * num_std)
    df_result['bb_lower'] = df_result['bb_middle'] - (df_result['bb_std'] * num_std)

    # Calculate bandwidth (for volatility)
    df_result['bb_bandwidth'] = (df_result['bb_upper'] - df_result['bb_lower']) / df_result['bb_middle']

    # Calculate percent B (where price is relative to the bands)
    df_result['bb_percent_b'] = (df_result['Close'] - df_result['bb_lower']) / (
                df_result['bb_upper'] - df_result['bb_lower'])

    return df_result


def calculate_rsi(df, window=14):
    """Calculate RSI (Relative Strength Index)"""
    df_result = df.copy()

    # Calculate daily price changes
    delta = df_result['Close'].diff()

    # Create gain and loss columns
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    # Calculate average gain and loss
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window).mean()

    # Calculate RS (Relative Strength)
    rs = avg_gain / avg_loss.replace(0, 1e-10)  # Avoid division by zero

    # Calculate RSI
    df_result['rsi'] = 100 - (100 / (1 + rs))

    return df_result


def calculate_adx(df, window=14):
    """Calculate ADX (Average Directional Index)"""
    df_result = df.copy()

    # Calculate True Range
    df_result['high_minus_low'] = df_result['High'] - df_result['Low']
    df_result['high_minus_prev_close'] = abs(df_result['High'] - df_result['Close'].shift(1))
    df_result['low_minus_prev_close'] = abs(df_result['Low'] - df_result['Close'].shift(1))
    df_result['tr'] = df_result[['high_minus_low', 'high_minus_prev_close', 'low_minus_prev_close']].max(axis=1)

    # Calculate Directional Movement
    df_result['up_move'] = df_result['High'] - df_result['High'].shift(1)
    df_result['down_move'] = df_result['Low'].shift(1) - df_result['Low']

    # Calculate +DM and -DM
    df_result['+dm'] = np.where(
        (df_result['up_move'] > df_result['down_move']) & (df_result['up_move'] > 0),
        df_result['up_move'],
        0
    )

    df_result['-dm'] = np.where(
        (df_result['down_move'] > df_result['up_move']) & (df_result['down_move'] > 0),
        df_result['down_move'],
        0
    )

    # Calculate Smoothed Averages
    df_result['tr_' + str(window)] = df_result['tr'].rolling(window=window).mean()
    df_result['+dm_' + str(window)] = df_result['+dm'].rolling(window=window).mean()
    df_result['-dm_' + str(window)] = df_result['-dm'].rolling(window=window).mean()

    # Calculate +DI and -DI
    df_result['+di_' + str(window)] = 100 * df_result['+dm_' + str(window)] / df_result['tr_' + str(window)].replace(0,
                                                                                                                     1e-10)
    df_result['-di_' + str(window)] = 100 * df_result['-dm_' + str(window)] / df_result['tr_' + str(window)].replace(0,
                                                                                                                     1e-10)

    # Calculate Directional Index
    df_result['dx_' + str(window)] = 100 * abs(df_result['+di_' + str(window)] - df_result['-di_' + str(window)]) / \
                                     (df_result['+di_' + str(window)] + df_result['-di_' + str(window)]).replace(0,
                                                                                                                 1e-10)

    # Calculate ADX - smoothed DX
    df_result['adx_' + str(window)] = df_result['dx_' + str(window)].rolling(window=window).mean()

    # Simplified column names for ease of use
    df_result['+di'] = df_result['+di_' + str(window)]
    df_result['-di'] = df_result['-di_' + str(window)]
    df_result['adx'] = df_result['adx_' + str(window)]

    return df_result


def calculate_obv(df):
    """Calculate OBV (On-Balance Volume)"""
    df_result = df.copy()

    # Calculate price change
    df_result['price_change'] = df_result['Close'].diff()

    # Determine volume direction based on price movement
    df_result['volume_sign'] = np.where(
        df_result['price_change'] > 0,
        1,
        np.where(df_result['price_change'] < 0, -1, 0)
    )

    # Calculate OBV change and cumulative OBV
    df_result['obv_change'] = df_result['Volume'] * df_result['volume_sign']
    df_result['obv'] = df_result['obv_change'].cumsum()

    return df_result


def preprocess_data(df):
    """Calculate all required indicators and prepare the data"""

    # Verify required columns
    required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame")

    # Calculate indicators
    df = calculate_macd(df)
    df = calculate_bollinger_bands(df)
    df = calculate_rsi(df)
    df = calculate_adx(df)
    df = calculate_obv(df)

    return df
