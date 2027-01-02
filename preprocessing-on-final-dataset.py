import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\Nishka Bisht\Desktop\COLLEGE\Project\processed_data_1jan.csv")

df_new = pd.DataFrame()

df_new['received_at'] = np.repeat(df['received_at'].values, 10)     #Repeating timestamp for all 10 readings

df_new['Sample'] = np.tile(np.arange(1, 11), len(df))               #Add a sample number

for axis in ['AX', 'AY', 'AZ', 'GX', 'GY', 'GZ']:                   #Reshaping all six sensor axes

    columns = [f'{axis}-{i}' for i in range(1, 11)]
    df_new[axis] = df[columns].to_numpy().flatten()                 #flatten is used to actually separate the 10 values into different lines

df_new['Device_ID'] = np.repeat(df['device_id'].values, 10)         #Repeat same device ID for all 10 readings
df_new.insert(0, 'Time(ms)', np.arange(len(df_new)) * 200)

for axis in ['AX', 'AY', 'AZ']:                                     #converting accelerometer values to m/s^2

    raw = df_new[axis].astype('int64')
    signed = np.where(raw >= 32768, raw - 65536, raw)
    df_new[axis] = signed * (9.8 / 32768)

for axis in ['GX', 'GY', 'GZ']:                                     #converting gyro values to dps

    raw = df_new[axis].astype('int64')
    signed = np.where(raw >= 32768, raw - 65536, raw)
    df_new[axis] = signed * (245 / 32768)

# SENSOR FUSION IMPLEMENTATION

dt = 0.2                    # Sampling interval = 200 ms
tau = 4.0                   # Time constant of complementary filter

alpha = tau / (tau + dt)

print("Alpha:", alpha)

n = len(df_new)             # Total number of readings


# ACCELEROMETER DERIVED VALUES

ax = df_new['AX'].to_numpy()
ay = df_new['AY'].to_numpy()
az = df_new['AZ'].to_numpy()

# Magnitude of acceleration

df_new['Acc_Mag'] = np.sqrt(ax**2 + ay**2 + az**2)

# Calculating roll and pitch in radians

roll = np.arctan2(ay, az)

pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))

# Converting radians to degrees

roll_acc = np.degrees(roll)
pitch_acc = np.degrees(pitch)

df_new['Roll_Acc'] = roll_acc
df_new['Pitch_Acc'] = pitch_acc

print(df_new[['Acc_Mag', 'Roll_Acc', 'Pitch_Acc']].head(15))

# GYROSCOPE DERIVED VALUES

gx = df_new['GX'].to_numpy()
gy = df_new['GY'].to_numpy()
gz = df_new['GZ'].to_numpy()

# Already in degrees per second
# No need to use np.degrees()

roll_gyro = np.zeros(n)
pitch_gyro = np.zeros(n)
yaw_gyro = np.zeros(n)

# Initialising angles using accelerometer readings

roll_gyro[0] = roll_acc[0]
pitch_gyro[0] = pitch_acc[0]
yaw_gyro[0] = 0.0

# Integrating angular velocity to obtain angles

for i in range(1, n):

    roll_gyro[i] = roll_gyro[i-1] + gx[i] * dt

    pitch_gyro[i] = pitch_gyro[i-1] + gy[i] * dt

    yaw_gyro[i] = yaw_gyro[i-1] + gz[i] * dt

df_new['Roll_Gyro'] = roll_gyro
df_new['Pitch_Gyro'] = pitch_gyro
df_new['Yaw_Gyro'] = yaw_gyro

# COMPLEMENTARY FILTER IMPLEMENTATION

roll_fused = np.zeros(n)
pitch_fused = np.zeros(n)

# Initialising fused angles

roll_fused[0] = roll_acc[0]
pitch_fused[0] = pitch_acc[0]

for i in range(1, n):

    # Prediction using gyroscope

    roll_pred = roll_fused[i-1] + gx[i] * dt

    pitch_pred = pitch_fused[i-1] + gy[i] * dt

    # Correction using accelerometer

    roll_fused[i] = (alpha * roll_pred +
                     (1-alpha) * roll_acc[i])

    pitch_fused[i] = (alpha * pitch_pred +
                      (1-alpha) * pitch_acc[i])

df_new['Roll_Fused'] = roll_fused
df_new['Pitch_Fused'] = pitch_fused

# VERTICAL ACCELERATION CORRECTION

# Converting fused angles from degrees to radians

roll_rad = np.radians(df_new['Roll_Fused'])
pitch_rad = np.radians(df_new['Pitch_Fused'])

# Calculating vertical component of acceleration

df_new['Vertical_Acc'] = (
    -df_new['AX'] * np.sin(pitch_rad)
    + df_new['AY'] * np.sin(roll_rad) * np.cos(pitch_rad)
    + df_new['AZ'] * np.cos(roll_rad) * np.cos(pitch_rad)
)

# Gravity compensation

g = 9.8

df_new['Vertical_Acc_Linear'] = df_new['Vertical_Acc'] - g

print(df_new[['AX', 'AY', 'AZ',
              'Roll_Fused', 'Pitch_Fused',
              'Vertical_Acc',
              'Vertical_Acc_Linear']].head(20))

print(df_new[['Roll_Acc', 'Roll_Gyro', 'Roll_Fused',
              'Pitch_Acc', 'Pitch_Gyro', 'Pitch_Fused']].head(20))

# PLOTTING RESULTS

limit = min(2000, n)

time = df_new['Time(ms)'].to_numpy()[:limit] / 1000

# ROLL COMPARISON

plt.figure(figsize=(14, 6))

plt.plot(time, roll_acc[:limit],
         label='Accelerometer',
         color='blue', alpha=0.5)

plt.plot(time, roll_fused[:limit],
         label='Fused',
         color='red')

plt.xlabel('Time (seconds)')
plt.ylabel('Roll Angle (degrees)')
plt.title('Roll: Accelerometer vs Fused')

plt.legend()
plt.grid()
plt.show()


# PITCH COMPARISON

plt.figure(figsize=(14, 6))

plt.plot(time, pitch_acc[:limit],
         label='Accelerometer',
         color='blue', alpha=0.5)

plt.plot(time, pitch_fused[:limit],
         label='Fused',
         color='red')

plt.xlabel('Time (seconds)')
plt.ylabel('Pitch Angle (degrees)')
plt.title('Pitch: Accelerometer vs Fused')

plt.legend()
plt.grid()
plt.show()

#print(df_new.head(20))
df_new.to_csv('2jan-dataset-final.csv')