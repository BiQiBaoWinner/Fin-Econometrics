import baostock as bs
import pandas as pd
import pickle
import os
from tqdm import tqdm

# Load stock list
with open('/home/zhuzhoufan/zhaoyingbo/金融计量/data/stock_list.pkl', 'rb') as f:
    stock_list = pickle.load(f)

# Directory to save data
data_dir = '/home/zhuzhoufan/zhaoyingbo/金融计量/data/baostock_data/stock_data_new'
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

# Date range
start_date_str = "2020-01-01"
end_date_str = "2025-10-09"

# Login baostock
lg = bs.login()
# Display login feedback information
print('login respond error_code:'+lg.error_code)
print('login respond  error_msg:'+lg.error_msg)

# Download data for each stock
for stock in tqdm(stock_list, desc="Downloading stock data"):
    # Convert stock code format e.g., 300001.XSHE -> sz.300001
    code_parts = stock.split('.')
    stock_code = code_parts[0]
    if code_parts[1] == 'XSHE':
        bs_code = f"sz.{stock_code}"
    elif code_parts[1] == 'XSHG':
        bs_code = f"sh.{stock_code}"
    else:
        print(f"Unknown exchange for {stock}, skipping.")
        continue
    
    try:
        rs = bs.query_history_k_data_plus(bs_code,
            "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,isST",
            start_date=start_date_str, end_date=end_date_str,
            frequency="d", adjustflag="1") # 1: qfq, 2: hfq, 3: no adjustment
        
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())
        
        if data_list:
            df = pd.DataFrame(data_list, columns=rs.fields)
            # Save to CSV
            file_path = os.path.join(data_dir, f"{stock_code}_{start_date_str.replace('-', '')}_{end_date_str.replace('-', '')}.csv")
            df.to_csv(file_path, index=False)
        else:
            print(f"No data for {bs_code}")
            
    except Exception as e:
        print(f"Error downloading {bs_code}: {e}")

# Logout
bs.logout()

print("Download complete")