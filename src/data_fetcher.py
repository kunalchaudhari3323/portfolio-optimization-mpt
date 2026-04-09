import yfinance as yf

def fetch_stock_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end)

    print(data.columns)  

    return data['Close']  

