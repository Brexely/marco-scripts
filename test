import serial

ser = serial.Serial('COM7', 9600, timeout=1)  # adjust port
while True:
    data = ser.read(32)  # read whatever's waiting, up to 32 bytes
    if data:
        print("HEX:", data.hex())
        print("ASCII:", data)