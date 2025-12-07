// src/main.rs — ИТОГОВАЯ РАБОЧАЯ ВЕРСИЯ

use anyhow::Result;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::prelude::*;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Float = f64;
type Data = Array2<Float>;
type Target = Array1<Float>;
type Weights = Array1<Float>;

trait MlTrainer {
    fn name(&self) -> &'static str;
    fn train(&self, x: &Data, y: &Target, epochs: usize, lr: Float) -> Result<Weights>;
}

#[tokio::main]
async fn main() -> Result<()> {
    let (x_train, y_train) = generate_dataset(200_000, 10);
    let epochs = 30;
    let lr = 0.01;

    let trainers: Vec<Box<dyn MlTrainer + Send + Sync>> = vec![
        Box::new(StdThreadTrainer),
        Box::new(ThreadBuilderTrainer),
        Box::new(TokioTrainer),
        Box::new(RayonTrainer),
        Box::new(CrossbeamTrainer),
    ];

    for trainer in trainers {
        println!("\nЗапуск: {}", trainer.name());
        let start = Instant::now();
        let weights = trainer.train(&x_train, &y_train, epochs, lr)?;
        let duration = start.elapsed();
        println!("Готово за: {:.3} сек | Первые веса: {:+.4?}", 
                 duration.as_secs_f64(), 
                 weights.slice(ndarray::s![..3]));
    }
    Ok(())
}

fn generate_dataset(n_samples: usize, n_features: usize) -> (Data, Target) {
    let mut rng = rand::thread_rng();
    let x = Array2::from_shape_fn((n_samples, n_features), |_| rng.gen_range(-5.0..5.0));
    let true_weights = Array1::from_iter((1..=n_features).map(|i| i as Float));
    let noise = Array1::from_shape_fn(n_samples, |_| rng.gen_range(-1.0..1.0));
    let y = x.dot(&true_weights) + &noise;
    (x, y)
}

// Ключевое исправление: убираем & из вычитания
fn gradient_step(x: ArrayView2<Float>, y: ArrayView1<Float>, w: &mut Weights, lr: Float) {
    let n = x.nrows() as Float;
    let pred = x.dot(w);
    let error = pred - y;  // ← БЕЗ &
    let grad = x.t().dot(&error) / n;
    *w = w.clone() - &(grad * lr);
}

// 1. std::thread — клонирование батчей
struct StdThreadTrainer;
impl MlTrainer for StdThreadTrainer {
    fn name(&self) -> &'static str { "std::thread (батчи)" }
    fn train(&self, x: &Data, y: &Target, epochs: usize, lr: Float) -> Result<Weights> {
        let mut w = Weights::zeros(x.ncols());
        let n_batches = 4;
        let batch_size = x.nrows() / n_batches;

        for _ in 0..epochs {
            let mut handles = vec![];
            for i in 0..n_batches {
                let start = i * batch_size;
                let end = if i == n_batches - 1 { x.nrows() } else { (i + 1) * batch_size };
                let x_batch = x.slice(ndarray::s![start..end, ..]).to_owned();
                let y_batch = y.slice(ndarray::s![start..end]).to_owned();
                let mut w_batch = w.clone();

                let handle = std::thread::spawn(move || {
                    for _ in 0..10 {
                        gradient_step(x_batch.view(), y_batch.view(), &mut w_batch, lr);
                    }
                    w_batch
                });
                handles.push(handle);
            }

            let mut w_new = Weights::zeros(w.len());
            for h in handles {
                w_new += &h.join().unwrap();
            }
            w = w_new / n_batches as Float;
        }
        Ok(w)
    }
}

// 2. thread::Builder — клонируем данные один раз
struct ThreadBuilderTrainer;
impl MlTrainer for ThreadBuilderTrainer {
    fn name(&self) -> &'static str { "thread::Builder" }
    fn train(&self, x: &Data, y: &Target, epochs: usize, lr: Float) -> Result<Weights> {
        let x_owned = x.to_owned();
        let y_owned = y.to_owned();
        let mut w = Weights::zeros(x.ncols());

        for _ in 0..epochs {
            let x_cloned = x_owned.clone();  // ← клонируем каждый раз
            let y_cloned = y_owned.clone();

            let handle = std::thread::Builder::new()
                .name("ml-worker".into())
                .spawn(move || {
                    let mut w_local = w.clone();
                    for _ in 0..epochs {
                        gradient_step(x_cloned.view(), y_cloned.view(), &mut w_local, lr);
                    }
                    w_local
                })?;

            w = handle.join().map_err(|_| anyhow::anyhow!("Поток упал"))?;
        }
        Ok(w)
    }
}

// 3. tokio — используем Arc
struct TokioTrainer;
impl MlTrainer for TokioTrainer {
    fn name(&self) -> &'static str { "tokio::spawn" }
    fn train(&self, x: &Data, y: &Target, epochs: usize, lr: Float) -> Result<Weights> {
        tokio::runtime::Handle::current().block_on(async {
            let x = Arc::new(x.clone());
            let y = Arc::new(y.clone());
            let mut w = Weights::zeros(x.ncols());

            for _ in 0..epochs {
                let mut tasks = vec![];
                for _ in 0..8 {
                    let x_c = x.clone();
                    let y_c = y.clone();
                    let mut w_task = w.clone();

                    tasks.push(tokio::spawn(async move {
                        for _ in 0..6 {
                            gradient_step(x_c.view(), y_c.view(), &mut w_task, lr);
                        }
                        w_task
                    }));
                }

                let results = futures::future::join_all(tasks).await;
                w = results.into_iter()
                    .map(|r| r.unwrap())
                    .fold(Weights::zeros(w.len()), |acc, v| acc + v)
                    / 8.0;
            }
            Ok(w)
        })
    }
}

// 4. rayon — Arc + clone
struct RayonTrainer;
impl MlTrainer for RayonTrainer {
    fn name(&self) -> &'static str { "rayon" }
    fn train(&self, x: &Data, y: &Target, epochs: usize, lr: Float) -> Result<Weights> {
        let x = Arc::new(x.clone());
        let y = Arc::new(y.clone());
        let mut w = Weights::zeros(x.ncols());

        for _ in 0..epochs {
            let updates: Vec<_> = (0..8).into_par_iter().map(|_| {
                let mut w_local = w.clone();
                gradient_step(x.view(), y.view(), &mut w_local, lr);
                w_local
            }).collect();

            w = updates.iter().cloned().fold(Weights::zeros(w.len()), |a, b| a + b) / 8.0;
        }
        Ok(w)
    }
}

// 5. crossbeam::scope — Arc<Mutex<Weights>>
struct CrossbeamTrainer;
impl MlTrainer for CrossbeamTrainer {
    fn name(&self) -> &'static str { "crossbeam::scope" }
    fn train(&self, x: &Data, y: &Target, epochs: usize, lr: Float) -> Result<Weights> {
        let w_shared = Arc::new(Mutex::new(Weights::zeros(x.ncols())));
        let x = Arc::new(x.clone());
        let y = Arc::new(y.clone());

        for _ in 0..epochs {
            crossbeam::scope(|s| {
                for _ in 0..4 {
                    let w_guard = Arc::clone(&w_shared);
                    let x_c = Arc::clone(&x);
                    let y_c = Arc::clone(&y);

                    s.spawn(move |_| {
                        let mut w_local = { w_guard.lock().unwrap().clone() };
                        gradient_step(x_c.view(), y_c.view(), &mut w_local, lr);
                        *w_guard.lock().unwrap() = w_local;
                    });
                }
            })
            .map_err(|_| anyhow::anyhow!("Ошибка в scoped threads"))?;
        }

        Ok(Arc::try_unwrap(w_shared).unwrap().into_inner().unwrap())
    }
}
