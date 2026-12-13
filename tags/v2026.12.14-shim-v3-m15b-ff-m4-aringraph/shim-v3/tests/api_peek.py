import infinicore

print("from_blob:", infinicore.from_blob.__doc__)
print("add:", infinicore.add.__doc__)
print("sync_device:", infinicore.sync_device.__doc__)
print("device:", infinicore.device)
attrs = [a for a in dir(infinicore) if "blob" in a.lower() or "stream" in a.lower()]
print("blob/stream attrs:", attrs)
