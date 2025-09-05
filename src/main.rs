use eframe::{egui::{self, Rounding}, NativeOptions};
use egui::{Color32, Pos2, Rect};
use std::f32::consts::PI;

const FFT_SIZE: usize = 1024; // Must be a power of 2 for this simple FFT
const NUM_BINS: usize = 64;

fn main() -> Result<(), eframe::Error> {
    let options = NativeOptions::default();
    eframe::run_native(
        "Frequency Visualizer (No Libraries)",
        options,
        Box::new(|_cc| Ok(Box::<MyApp>::default())),
    )
}

struct MyApp {
    phase1: f32,
    phase2: f32,
    phase3: f32,
    frequency_bins: Vec<f32>,
}

impl Default for MyApp {
    fn default() -> Self {
        Self {
            phase1: 0.0,
            phase2: 0.0,
            phase3: 0.0,
            frequency_bins: vec![0.0; NUM_BINS],
        }
    }
}

impl eframe::App for MyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Synthesised Audio Spectrum");
            ui.label("This visualizer generates audio in real-time and computes the FFT from scratch.");
            
            // --- 1. Generate Synthetic Audio Signal ---
            // A mix of 3 sine waves for interesting visualization
            let mut signal = [Complex::new(0.0, 0.0); FFT_SIZE];
            for i in 0..FFT_SIZE {
                let time = i as f32 / 44100.0; // Assume 44.1kHz sample rate
                
                // Low frequency tone
                let wave1 = 0.5 * (self.phase1 + 2.0 * PI * 120.0 * time).sin(); 
                // Mid frequency tone
                let wave2 = 0.3 * (self.phase2 + 2.0 * PI * 440.0 * time).sin();
                // High frequency tone that changes with mouse position
                let mouse_pos = ctx.input(|i| i.pointer.hover_pos().unwrap_or_default());
                let high_freq = 1000.0 + (mouse_pos.x % 500.0) * 4.0;
                let wave3 = 0.2 * (self.phase3 + 2.0 * PI * high_freq * time).sin();
                
                // Apply a Hann window to the combined signal
                let window = 0.5 * (1.0 - (2.0 * PI * i as f32 / (FFT_SIZE - 1) as f32).cos());
                signal[i].re = (wave1 + wave2 + wave3) * window;
            }

            // Update phase for next frame to make the waves move
            self.phase1 += 2.0 * PI * 120.0 * (FFT_SIZE as f32 / 44100.0);
            self.phase2 += 2.0 * PI * 440.0 * (FFT_SIZE as f32 / 44100.0);
            let mouse_pos = ctx.input(|i| i.pointer.hover_pos().unwrap_or_default());
            let high_freq = 1000.0 + (mouse_pos.x % 500.0) * 4.0;
            self.phase3 += 2.0 * PI * high_freq * (FFT_SIZE as f32 / 44100.0);


            // --- 2. Perform FFT ---
            let mut fft_output = signal;
            fft(&mut fft_output);

            // --- 3. Process FFT Output into Bins ---
            for bin in self.frequency_bins.iter_mut() { *bin = 0.0; }

            for i in 0..FFT_SIZE / 2 {
                let magnitude = fft_output[i].magnitude();
                let bin_index = (i as f32 * NUM_BINS as f32 / (FFT_SIZE as f32 / 2.0)) as usize;
                if bin_index < NUM_BINS {
                    self.frequency_bins[bin_index] = self.frequency_bins[bin_index].max(magnitude);
                }
            }
            
            // --- 4. Draw the Visualisation ---
            let (rect, _response) = ui.allocate_exact_size(ui.available_size(), egui::Sense::hover());
            draw_bars(ui, rect, &self.frequency_bins);

            // Request a repaint to create an animation loop
            ctx.request_repaint();
        });
    }
}

/// Simple drawing function for the frequency bars
fn draw_bars(ui: &mut egui::Ui, rect: Rect, bins: &[f32]) {
    let painter = ui.painter();
    let bar_width = rect.width() / NUM_BINS as f32;
    let max_magnitude = bins.iter().cloned().fold(0.0, f32::max).max(1.0); // Avoid division by zero

    for (i, bin_val) in bins.iter().enumerate() {
        let normalized_height = (bin_val / max_magnitude).sqrt(); // Sqrt for better visual scaling
        let bar_height = normalized_height * rect.height();
        
        let bar_rect = Rect {
            min: Pos2::new(rect.min.x + (i as f32 * bar_width), rect.max.y - bar_height),
            max: Pos2::new(rect.min.x + ((i + 1) as f32 * bar_width), rect.max.y),
        };

        // Create a simple gradient for color
        let color = Color32::from_rgb(
            (100.0 * (1.0 - normalized_height) + 255.0 * normalized_height) as u8,
            (200.0 * normalized_height) as u8,
            (255.0 * (1.0 - normalized_height) + 100.0 * normalized_height) as u8,
        );
        
        painter.add(egui::Shape::rect_filled(bar_rect.shrink(1.0), Rounding::ZERO, color));
    }
}

#[derive(Clone, Copy, Default)]
struct Complex { re: f32, im: f32 }

impl Complex {
    fn new(re: f32, im: f32) -> Self { Self { re, im } }
    fn magnitude(self) -> f32 { (self.re * self.re + self.im * self.im).sqrt() }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self { Self::new(self.re + rhs.re, self.im + rhs.im) }
}
impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self { Self::new(self.re - rhs.re, self.im - rhs.im) }
}
impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.re * rhs.re - self.im * rhs.im, self.re * rhs.im + self.im * rhs.re)
    }
}

/// Performs a Fast Fourier Transform (in-place)
fn fft(buf: &mut [Complex]) {
    let n = buf.len();
    if n <= 1 { return; }

    // Radix-2 Cooley-Tukey FFT requires bit-reversal permutation
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Main FFT passes
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let wlen = Complex::new(ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let mut w = Complex::new(1.0, 0.0);
            for j in 0..(len / 2) {
                let u = buf[i + j];
                let v = buf[i + j + len / 2] * w;
                buf[i + j] = u + v;
                buf[i + j + len / 2] = u - v;
                w = w * wlen;
            }
            i += len;
        }
        len <<= 1; // len *= 2
    }
}