from sanic import Sanic
from sanic.response import text
from sanic.response import json as responseJson
from sanic_ext import render
import pandas as pd
import json
import os
import shutil
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, root_mean_squared_error
from urllib.parse import unquote

app = Sanic("ANNGoldar")
app.static('/static', './static')

universe = {"page": "home", "config": json.load(open("data/config.json"))}


def createModel(n):
    d = os.getcwd()
    path_folder = os.path.join(d, "model", n)

    if os.path.exists(path_folder):
        return False

    os.makedirs(path_folder)
    print(f"Folder '{n}' berhasil dibuat di direktori saat ini: {path_folder}")
    return True


def deleteModel(n):
    d = os.getcwd()
    path_folder = os.path.join(d, "model", n)

    if os.path.exists(path_folder):
        shutil.rmtree(path_folder)
        print(
            f"Folder '{n}' berhasil dihapus di direktori saat ini: {path_folder}")
        return True
    return False


@app.get("/")
async def index(request):
    universe["config"] = json.load(open("data/config.json"))
    universe["page"] = "home"
    return await render(
        "home.html", context={"universe": universe}
    )


@app.get("/config")
async def get_config(request):
    universe["config"] = json.load(open("data/config.json"))
    config = json.load(open("data/config.json"))
    return responseJson(config)


@app.post("/config")
async def set_config(request):
    config = json.load(open("data/config.json"))
    config["theme"] = request.form.get("theme")
    json.dump(config, open("data/config.json", "w"))
    return responseJson(config)


@app.get("/dataset")
async def dataset(request):
    universe["config"] = json.load(open("data/config.json"))
    universe["page"] = "dataset"
    return await render(
        "dataset.html", context={"universe": universe}
    )

@app.post("/dataset")
async def dataset_post(request):
    try:
        df = pd.read_csv("data/all.csv")
        
        # Handle form data
        tanggal = request.form.get('tanggal')  # This comes as YYYY-MM-DD
        # Convert date format from YYYY-MM-DD to M/D/YYYY and extract month
        try:
            date_obj = pd.to_datetime(tanggal)
            # Convert to M/D/YYYY format
            formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
            bulan = float(date_obj.month)  # Use float to match existing data format
        except Exception as e:
            print(f"Error parsing date {tanggal}: {e}")
            # Fallback: try to extract components from YYYY-MM-DD format
            try:
                year, month, day = tanggal.split('-')
                formatted_date = f"{int(month)}/{int(day)}/{year}"
                bulan = float(month)
            except:
                formatted_date = tanggal
                bulan = 1.0
        
        form_data = {
            'Tanggal': formatted_date,
            'Bulan': bulan,
            'Golongan': request.form.get('golongan'),
            'Stok': int(request.form.get('stok')),
            'DonorMasuk': int(request.form.get('donor_masuk')),
            'JenisPermintaan': request.form.get('jenis_permintaan'),
            'Permintaan': int(request.form.get('permintaan'))
        }
        new_rows = pd.DataFrame([form_data])
        
        df = pd.concat([df, new_rows], ignore_index=True)
        df.to_csv("data/all.csv", index=False)
        
        universe["config"] = json.load(open("data/config.json"))
        universe["page"] = "dataset"
        universe["message"] = "Data berhasil ditambahkan!"
        universe["message_type"] = "success"
        
    except Exception as e:
        universe["config"] = json.load(open("data/config.json"))
        universe["page"] = "dataset"
        universe["message"] = f"Error: {str(e)}"
        universe["message_type"] = "error"
    
    return await render(
        "dataset.html", context={"universe": universe}
    )


@app.get("/visualisasi")
async def visualisasi(request):
    universe["config"] = json.load(open("data/config.json"))
    universe["page"] = "visualisasi"
    return await render(
        "visualisasi.html", context={"universe": universe}
    )


@app.get("/pelatihan")
async def pelatihan(request):
    universe["config"] = json.load(open("data/config.json"))
    universe["page"] = "pelatihan"
    return await render(
        "pelatihan.html", context={"universe": universe}
    )

@app.get("/prediksi")
async def prediksi(request):
    universe["config"] = json.load(open("data/config.json"))
    universe["page"] = "prediksi"
    return await render(
        "prediksi.html", context={"universe": universe}
)


# API
@app.get("/api/dataset")
async def get_dataset(request):
    df = pd.read_csv("data/all.csv")
    data = df.to_dict(orient="records")
    return responseJson(data)

@app.post("/api/dataset")
async def post_dataset(request):
    try:
        df = pd.read_csv("data/all.csv")
        
        # Check if request has JSON data
        if hasattr(request, 'json') and request.json:
            # Handle JSON data (existing functionality)
            new_data = request.json.get("data")
            if isinstance(new_data, dict):
                new_data = [new_data]
            # Extract month from date if it exists and convert format
            for item in new_data:
                if 'Tanggal' in item and item['Tanggal']:
                    try:
                        # Parse date string (assuming YYYY-MM-DD format from HTML input)
                        date_obj = pd.to_datetime(item['Tanggal'])
                        # Convert to M/D/YYYY format to match existing data
                        item['Tanggal'] = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
                        item['Bulan'] = float(date_obj.month)
                    except Exception as e:
                        print(f"Error parsing date {item['Tanggal']}: {e}")
                        # Fallback: try to extract from YYYY-MM-DD format
                        try:
                            year, month, day = item['Tanggal'].split('-')
                            item['Tanggal'] = f"{int(month)}/{int(day)}/{year}"
                            item['Bulan'] = float(month)
                        except:
                            item['Bulan'] = 1.0  # Default to January if parsing fails
            new_rows = pd.DataFrame(new_data)
        elif hasattr(request, 'form') and request.form:
            # Handle form data (new functionality)
            tanggal = request.form.get('tanggal')  # This comes as YYYY-MM-DD
            # Convert date format and extract month
            try:
                date_obj = pd.to_datetime(tanggal)
                # Convert to M/D/YYYY format
                formatted_date = f"{date_obj.month}/{date_obj.day}/{date_obj.year}"
                bulan = float(date_obj.month)
            except Exception as e:
                print(f"Error parsing date {tanggal}: {e}")
                # Fallback: try to extract from YYYY-MM-DD format
                try:
                    year, month, day = tanggal.split('-')
                    formatted_date = f"{int(month)}/{int(day)}/{year}"
                    bulan = float(month)
                except:
                    formatted_date = tanggal
                    bulan = 1.0
            
            form_data = {
                'Tanggal': formatted_date,
                'Bulan': bulan,
                'Golongan': request.form.get('golongan'),
                'Stok': int(request.form.get('stok')),
                'DonorMasuk': int(request.form.get('donor_masuk')),
                'JenisPermintaan': request.form.get('jenis_permintaan'),
                'Permintaan': int(request.form.get('permintaan'))
            }
            new_rows = pd.DataFrame([form_data])
        else:
            return responseJson({"message": "No data provided", "success": False}, status=400)
        
        df = pd.concat([df, new_rows], ignore_index=True)
        df.to_csv("data/all.csv", index=False)
        
        return responseJson({"message": "Dataset berhasil diperbarui", "success": True}, status=200)
    except Exception as e:
        return responseJson({"message": f"Error: {str(e)}", "success": False}, status=500)


@app.get("/api/pelatihan")
async def get_pelatihan(request):
    # Ambil semua nama folder langsung di dalam folder 'model'
    folder_list = [
        name for name in os.listdir('model')
        if os.path.isdir(os.path.join('model', name))
    ]

    # Buat list untuk menampung isi metadata.json
    metadata_list = []

    for folder in folder_list:
        metadata_path = os.path.join('model', folder, '11-metadata.json')

        if os.path.isfile(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    # Tambahkan info nama folder (opsional)
                    metadata['folder'] = folder
                    metadata_list.append(metadata)
            except json.JSONDecodeError:
                print(
                    f"⚠️ File metadata.json di folder '{folder}' bukan JSON valid — dilewati.")
    return responseJson(metadata_list)


@app.post("/api/pelatihan")
async def runPelatihan(request):
    name = request.form.get("name")
    testsize = float(request.form.get("testsize"))
    learningrate = float(request.form.get("learningrate"))
    maxiter = int(request.form.get("maxiter"))
    metadata = {
        "name": name,
        "testsize": testsize,
        "learningrate": learningrate,
        "maxiter": maxiter}
    if createModel(name):
        df = pd.read_csv("data/all.csv")
        df.to_csv(f"model/{name}/01-dataset.csv", index=False)

        df_ab = df[df["Golongan"] == "AB"].copy()

        # Membuat Deret Data
        customDf = df_ab.copy()
        customDf['Tanggal'] = pd.to_datetime(customDf['Tanggal'])
        customDf = customDf.set_index('Tanggal')

        # Buat range tanggal lengkap
        full_index = pd.date_range(
            start=customDf.index.min(), end=customDf.index.max(), freq='D')

        # Reindex dan isi nilai default
        df_full = customDf.reindex(full_index)
        df_full['Bulan'] = df_full['Bulan'].fillna(method='ffill').astype(int)
        df_full['Golongan'] = df_full['Golongan'].fillna(method='ffill')
        df_full['Stok'] = df_full['Stok'].fillna(method='ffill').astype(int)
        df_full['DonorMasuk'] = df_full['DonorMasuk'].fillna(0).astype(int)
        df_full['Permintaan'] = df_full['Permintaan'].fillna(0).astype(int)
        df_full['JenisPermintaan'] = df_full['JenisPermintaan'].fillna('Rutin')

        # Reset index dan ubah nama
        df_full = df_full.reset_index().rename(columns={'index': 'Tanggal'})
        df_full.to_csv(f"model/{name}/02-full.csv", index=False)

        # Set index ke kolom Tanggal
        df_full = df_full.set_index('Tanggal')

        # Ambil kolom target, misalnya 'Permintaan'
        stok_series = df_full['Permintaan']

        # Sliding window size
        window_size = 30

        # Buat X dan y
        X = []
        y = []
        index_y = []

        # Iterasi membuat window
        for i in range(len(stok_series) - window_size):
            window = stok_series[i:i+window_size].values
            target = stok_series[i+window_size]
            target_date = stok_series.index[i+window_size]

            X.append(window)
            y.append(target)
            index_y.append(target_date)

        # Konversi ke DataFrame
        X_df = pd.DataFrame(X, index=index_y)
        y_df = pd.Series(y, index=index_y, name='y')

        # Optional: beri nama kolom pada X
        X_df.columns = [f"t-{window_size - i}" for i in range(window_size)]

        # Gabungkan X dan y kalau perlu
        data_xy = pd.concat([X_df, y_df], axis=1)

        data_xy.to_csv(f"model/{name}/03-data_xy.csv")

        # Preprocessing
        # Misal data_xy adalah hasil gabungan X dan y seperti di jawaban sebelumnya
        X = data_xy.drop(columns='y').values
        y = data_xy['y'].values.reshape(-1, 1)

        # Scaling X dan y
        scaler_X = MinMaxScaler()
        X_scaled = scaler_X.fit_transform(X)

        scaler_y = MinMaxScaler()
        y_scaled = scaler_y.fit_transform(y)

        xyscaled = {
            "X_scaled": X_scaled.tolist(),
            "y_scaled": y_scaled.tolist()
        }
        with open(f"model/{name}/04-xyscaled.json", "w") as f:
            json.dump(xyscaled, f)

        # Save MinMaxScaler
        joblib.dump(scaler_X, f'model/{name}/scaler_X.pkl')
        joblib.dump(scaler_y, f'model/{name}/scaler_y.pkl')

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=testsize, random_state=42, shuffle=False)
        traintest = {
            "X_train": X_train.tolist(),
            "X_test": X_test.tolist(),
            "y_train": y_train.tolist(),
            "y_test": y_test.tolist()
        }
        with open(f"model/{name}/07-traintest.json", "w") as f:
            json.dump(traintest, f)

        # Build model
        model = Sequential([
            Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1)
        ])

        optimizer = Adam(learning_rate=learningrate)

        model.compile(optimizer=optimizer, loss='mse', metrics=['mae', 'mape'])

        # Train model
        early_stop = EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True)

        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=maxiter,
            batch_size=32,
            callbacks=[early_stop]
        )

        # Save history
        history = {
            "loss": history.history["loss"],
            "val_loss": history.history["val_loss"],
            "mae": history.history["mae"],
            "val_mae": history.history["val_mae"],
            "mape": history.history["mape"],
            "val_mape": history.history["val_mape"]
        }
        with open(f"model/{name}/08-history.json", "w") as f:
            json.dump(history, f)

        # Save model
        model.save(f"model/{name}/09-model.h5")

        # y_pred (testing)
        y_pred_scaled = model.predict(X_test)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        y_val_original = scaler_y.inverse_transform(y_test)

        predict = {
            "y_test": y_val_original.tolist(),
            "y_pred": y_pred.tolist()
        }
        with open(f"model/{name}/10-predict.json", "w") as f:
            json.dump(predict, f)

        rmse = root_mean_squared_error(y_val_original, y_pred)
        mape = mean_absolute_percentage_error(y_val_original, y_pred)

        metadata["rmse"] = rmse
        metadata["mape"] = mape

        with open(f"model/{name}/11-metadata.json", "w") as f:
            json.dump(metadata, f)

        return responseJson({"message": f'Pelatihan dengan nama {name} berhasil disimpan'}, status=200)
    return responseJson({"message": f'Pelatihan dengan nama {name} sudah ada'}, status=500)

@app.delete("/api/pelatihan/<name:str>")
async def delete_pelatihan(request, name):
    decoded_name = unquote(name)
    if deleteModel(decoded_name):
        return responseJson({"message": f'Pelatihan dengan nama {decoded_name} berhasil dihapus'}, status=200)
    return responseJson({"message": f'Pelatihan dengan nama {decoded_name} tidak ditemukan'}, status=404)

@app.post("/api/prediksi")
async def runPrediksi(request):
    try:
        name = request.form.get("model")
        n_days = int(request.form.get("n"))

        model = load_model(f'model/{name}/09-model.h5', compile=False)
        scaler_X = joblib.load(f'model/{name}/scaler_X.pkl')
        scaler_y = joblib.load(f'model/{name}/scaler_y.pkl')

        dataset = pd.read_csv(f'model/{name}/01-dataset.csv')
        data_xy = pd.read_csv(f'model/{name}/03-data_xy.csv', index_col=0, parse_dates=True)

        last_window = data_xy.drop(columns='y').iloc[-1].values
        last_window_scaled = scaler_X.transform([last_window])  # shape: (1, 30)

        predictions = []
        dates = []
        last_date = data_xy.index[-1]

        for i in range(n_days):
            pred_scaled = model.predict(last_window_scaled, verbose=0)
            pred = scaler_y.inverse_transform(pred_scaled)[0][0]

            predictions.append(pred)
            last_date += pd.Timedelta(days=1)
            dates.append(last_date)

            pred_scaled = scaler_y.transform([[pred]])[0][0]
            new_window_raw = np.append(last_window_scaled[0][1:], pred_scaled)
            last_window_scaled = new_window_raw.reshape(1, -1)


        forecast_df = pd.DataFrame({
            'Tanggal': dates,
            'Prediksi': predictions
        })
        
        forecast_df.reset_index(inplace=True) 
        forecast_df['Tanggal'] = forecast_df['Tanggal'].astype(str)  

        dataset_json = dataset.to_dict(orient='records')
        forecast_json = forecast_df.to_dict(orient='records')

        return responseJson({"message": f'data sebanyak {n_days} hari kedepan berhasil diprediksi',"dataset": dataset_json,
                "forecast": forecast_json}, status=200)
    
    except Exception as e:
        return responseJson({"message": str(e)}, status=500)
