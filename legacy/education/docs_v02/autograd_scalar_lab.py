import torch
w = torch.tensor(2.0, requires_grad=True)

x = torch.tensor(3.0)
target = torch.tensor(4.0)

prediction = w * x

loss = 0.5 * (prediction - target) **2

print('w:', w)
print('x:', x)
print('target:', target)
print('predition:', prediction)
print('loss:', loss)
print('w.grad before backward:', w.grad)

loss.backward()

print("w.grad after backward:", w.grad)
print("w after backward:", w)

optimizer = torch.optim.SGD([w], lr = 0.1)
optimizer.step()

print("w after optimizer step:", w)

new_prediction = w * x 
new_loss = 0.5 *(new_prediction-target)**2

print("New prediction:", new_prediction)
print("New loss:", new_loss)

new_loss.backward()

print("w.grad after second backward:", w.grad)

optimizer.zero_grad(set_to_none=True)
print('w.grad after zero_grad', w.grad)

fresh_prediction = w * x
fresh_loss = 0.5 * (fresh_prediction - target) ** 2

fresh_loss.backward()

print("Fresh gradient:", w.grad)