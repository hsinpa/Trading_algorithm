import pandas as pd

class XLSXReader:

    def read(self, file_path: str, xlsx_page: int, columns_name: list[str]) -> pd.DataFrame:
        wb = pd.ExcelFile(file_path)
        df = wb.parse(0)  # 0 is the index of the first sheet

        # Option 2: Read a specific sheet by name
        # df = excel_file.parse("Sheet1")  # Replace "Sheet1" with your sheet name

        # print(df.loc[[0], ['開盤價', '開盤價']].values)

        # List all column names
        # print(df.columns.tolist())
        return df[columns_name]



if __name__ == '__main__':
    reader = XLSXReader()
    pd_columns_data = reader.read(file_path='../../assets/data_tagging/範例K線圖.xlsx', xlsx_page=0, columns_name=[
        '開盤價', '開盤價', '最低價', '收盤價', '成交量'
    ])

    print(pd_columns_data.values)