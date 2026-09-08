import yfinance as yf
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt

class DataHandler:
    def __init__(self, ticker, start, end):
        self.ticker = ticker
        raw_data = yf.download(ticker, start=start, end=end)

        if raw_data.empty:
            raise ValueError(f"No data returned for '{ticker}'. Check the ticker and date range")

        if isinstance(raw_data.columns, pd.MultiIndex):
            raw_data.columns = raw_data.columns.get_level_values(0)

        self.full_data = self.day_dict(raw_data)
        self.total_days = len(self.full_data)
        self.current_index = 1

    def day_dict(self, df):
        close_prices = df["Close"]

        day_dict = {}
        for i, price in enumerate(close_prices, start=1):
            day_dict[f"Day {i}"] = round(float(price), 2)

        return day_dict

    def get_data_ut_current(self):
        return {
            f"Day {i}" : self.full_data[f"Day {i}"]
            for i in range(1, self.current_index + 1)
        }

    def get_current_price(self):
        return self.full_data[f"Day {self.current_index}"]

    def get_current_day_label(self):
        return f"Day {self.current_index}"

    def advance(self):
        if self.current_index < self.total_days:
            self.current_index += 1
            return True
        return False

    def reset(self):
        self.current_index = 1

class Signal():
    def __init__(self, close_prices):
        self.close = pd.Series(close_prices)

    def bollingerband(self):
            bb_output = {}
    
            dates = self.close.index
            prices = self.close.values
    
            upper_b = {}
            lower_b = {}
            
            middle_b = self.close.rolling(window=20).mean()
            
            std_ = {}
    
            for i in range(0, min(19, len(prices))):
                std_[i] = None
            for i in range(19, len(prices)):
                std_[i] = prices[i-19 : i].std()

            for i in range(0, min(19, len(prices))):
                upper_b[i] = None
                lower_b[i] = None
                middle_b[dates[i]] = None
                bb_output[dates[i]] = (middle_b[dates[i]], upper_b[i], lower_b[i])
            for i in range(19, len(prices)):
                upper_b[i] = middle_b[dates[i]] +(2 * std_[i])
                lower_b[i] = middle_b[dates[i]] -(2 * std_[i])
                upper_b[i] = float(round(upper_b[i]))
                lower_b[i] = float(round(lower_b[i]))
                bb_output[dates[i]] = (middle_b[dates[i]], upper_b[i], lower_b[i])
    
            return bb_output

    def rsi(self, period):
            
            dates = self.close.index
            prices = self.close.values
            
            rsi_output = {}
            
    
            for i in range(0, min(period - 1, len(prices))):
                rsi_output[dates[i]] = None
            for i in range(period - 1, len(prices)):
                positive_day = []
                negative_day = []
                for _ in range(i - period, i):
                    
                    change = prices[_] - prices[_ - 1]
                    if change > 0:
                        positive_day.append(change)
                    else:
                        negative_day.append(change)
    
                average_gain = sum(positive_day) / period
    
                average_loss = abs(sum(negative_day)) / period
    
                rsi_output[dates[i]] = float(round(100-(100/(1+average_gain/average_loss)), 2))
    
            return rsi_output


    def band_width(self):
        bb_output = self.bollingerband()

        upper_band = [val[1] if val[1] is not None else np.nan for val in bb_output.values()]
        lower_band = [val[2] if val[2] is not None else np.nan for val in bb_output.values()]
        band_width = {}
        dates = self.close.index

        for i in range(0, len(bb_output)):
            band_width[dates[i]] = upper_band[i] - lower_band[i]

        rolling_band_width = pd.Series(band_width).rolling(window=20)
        band_width_sma_20 = rolling_band_width.mean()
        band_width_std_20 = rolling_band_width.std()

        return band_width, band_width_sma_20, band_width_std_20

    def volatility_marker(self):
        band_width_output = self.band_width()
        band_width, band_width_sma_20, band_width_std_20 = band_width_output
        volatility_marker = {}
        dates = self.close.index

        for i in range(0, len(band_width)):
            if band_width[dates[i]] > band_width_sma_20[dates[i]] + (2 * band_width_std_20[dates[i]]):
                volatility_marker[dates[i]] = False
            else:
                volatility_marker[dates[i]] = True
        return pd.Series(volatility_marker)

    def rsi_crossed_above(self, period=14 , level=50):
        rsi_output = pd.Series(self.rsi(period))
        dates = rsi_output.index
        rsi = rsi_output.values
        rsi_lower_crossover = {}

        rsi_lower_crossover[dates[0]] = False
        for i in range(1, len(dates)):
            if rsi[i-1] is None or rsi[i] is None:
                rsi_lower_crossover[dates[i]] = False
            elif rsi[i-1] < level and rsi[i] >= level:
                rsi_lower_crossover[dates[i]] = True
            else:
                rsi_lower_crossover[dates[i]] = False

        rsi_lower_crossover = pd.Series(rsi_lower_crossover) 

        return rsi_lower_crossover


    def rsi_crossed_below(self, period=14 , level=70):
        rsi_output = pd.Series(self.rsi(period))
        dates = rsi_output.index
        rsi = rsi_output.values
        rsi_upper_crossover = {}

        rsi_upper_crossover[dates[0]] = False
        for i in range(1, len(dates)):
            if rsi[i-1] is None or rsi[i] is None:
                rsi_upper_crossover[dates[i]] = False
            elif rsi[i-1] > level and rsi[i] <= level:
                rsi_upper_crossover[dates[i]] = True
            else:
                rsi_upper_crossover[dates[i]] = False

        rsi_upper_crossover = pd.Series(rsi_upper_crossover) 

        return rsi_upper_crossover

    def proximity_lower_band(self, pct):
        bb_output  = self.bollingerband()
        lower_band = [val[2] if val[2] is not None else np.nan for val in bb_output.values()]
        dates = self.close.index
        prices = self.close.values

        proximity_lower_band = {}


        for i in range(0, len(dates)):
            if (lower_band[i] - lower_band[i] * (pct/100)) < prices[i] < (lower_band[i] + lower_band[i] * (pct/100)):
                proximity_lower_band[dates[i]] = True
            else:
                proximity_lower_band[dates[i]] = False

        return pd.Series(proximity_lower_band)

    def proximity_upper_band(self, pct):
        bb_output  = self.bollingerband()
        upper_band = [val[1] if val[1] is not None else np.nan for val in bb_output.values()]
        dates = self.close.index
        prices = self.close.values

        proximity_upper_band = {}


        for i in range(0, len(dates)):
            if (upper_band[i] - upper_band[i] * (pct/100)) < prices[i] < (upper_band[i] + upper_band[i] * (pct/100)):
                proximity_upper_band[dates[i]] = True
            else:
                proximity_upper_band[dates[i]] = False

        return pd.Series(proximity_upper_band)

    def generate_signals(self, pct=2):
        proximity_upper = self.proximity_upper_band(pct)
        proximity_lower = self.proximity_lower_band(pct)
        rsi_above = self.rsi_crossed_above()
        rsi_below = self.rsi_crossed_below()
        vol_ok = self.volatility_marker()

        buy_signal = rsi_above & proximity_lower #& vol_ok
        sell_signal = rsi_below & proximity_upper #& vol_ok

        return buy_signal, sell_signal




def run_backtest(handler):
    """Step through handler day-by-day, building close_prices incrementally
    and re-running Signal on it after each new day is added."""
    close_prices = {}
    signals_by_day = {}

    handler.reset()
    while True:
        day_label = handler.get_current_day_label()
        close_prices[day_label] = handler.get_current_price()

        signal = Signal(close_prices)
        buy_signal, sell_signal = signal.generate_signals()
        signals_by_day[day_label] = (buy_signal[day_label], sell_signal[day_label])

        if not handler.advance():
            break

    return close_prices, signals_by_day


def simulate_trades(close_prices, signals_by_day):
    """Turn buy/sell signals into a list of non-overlapping trades,
    each with the % price growth while the position was held."""
    trades = []
    holding = False
    entry_day = None
    entry_price = None

    for day, price in close_prices.items():
        buy, sell = signals_by_day[day]
        if not holding and buy:
            holding = True
            entry_day, entry_price = day, price
        elif holding and sell:
            trades.append({
                "entry_day": entry_day,
                "entry_price": entry_price,
                "exit_day": day,
                "exit_price": price,
                "pct_change": (price - entry_price) / entry_price * 100,
                "open": False,
            })
            holding = False

    if holding:
        last_day, last_price = list(close_prices.items())[-1]
        trades.append({
            "entry_day": entry_day,
            "entry_price": entry_price,
            "exit_day": last_day,
            "exit_price": last_price,
            "pct_change": (last_price - entry_price) / entry_price * 100,
            "open": True,
        })

    return trades


def plot_backtest(close_prices, signals_by_day):
    """Plot close price with buy/sell markers, shading each holding period
    and labeling it with the % growth achieved while the stock was held."""
    days = list(close_prices.keys())
    prices = list(close_prices.values())
    day_index = {day: i for i, day in enumerate(days)}
    trades = simulate_trades(close_prices, signals_by_day)

    buy_x = [day_index[d] for d in days if signals_by_day[d][0]]
    buy_y = [close_prices[d] for d in days if signals_by_day[d][0]]
    sell_x = [day_index[d] for d in days if signals_by_day[d][1]]
    sell_y = [close_prices[d] for d in days if signals_by_day[d][1]]

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(range(len(days)), prices, label="Close Price", color="steelblue", linewidth=1)
    ax.scatter(buy_x, buy_y, marker="^", color="green", s=100, zorder=5, label="Buy")
    ax.scatter(sell_x, sell_y, marker="v", color="red", s=100, zorder=5, label="Sell")

    for trade in trades:
        start = day_index[trade["entry_day"]]
        end = day_index[trade["exit_day"]]
        gain = trade["pct_change"] >= 0
        ax.axvspan(start, end, color="lightgreen" if gain else "lightcoral", alpha=0.2)

        label = f"{trade['pct_change']:+.1f}%" + (" (open)" if trade["open"] else "")
        ax.annotate(
            label,
            xy=((start + end) / 2, max(trade["entry_price"], trade["exit_price"])),
            xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9,
            color="darkgreen" if gain else "darkred",
        )

    tick_step = max(len(days) // 10, 1)
    tick_positions = range(0, len(days), tick_step)
    ax.set_xticks(list(tick_positions))
    ax.set_xticklabels([days[i] for i in tick_positions], rotation=45, ha="right")

    ax.set_xlabel("Day")
    ax.set_ylabel("Price")
    ax.set_title("Backtest: Price with Buy/Sell Signals")
    ax.legend()
    fig.tight_layout()

    return fig, trades


### Testing ###

handler = DataHandler("^GSPC", "2008-01-01", "2010-09-01")

close_prices, signals_by_day = run_backtest(handler)

for day, price in close_prices.items():
    buy, sell = signals_by_day[day]
    print(f" {day}: {price}  buy={buy} sell={sell}")

fig, trades = plot_backtest(close_prices, signals_by_day)
for trade in trades:
    status = "OPEN" if trade["open"] else "CLOSED"
    print(
        f"[{status}] {trade['entry_day']} @ {trade['entry_price']} -> "
        f"{trade['exit_day']} @ {trade['exit_price']}: {trade['pct_change']:+.2f}%"
    )
plt.show()

