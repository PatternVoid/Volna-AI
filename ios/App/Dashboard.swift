import SwiftUI

private enum Palette {
    static let night = Color(red: 7/255, green: 15/255, blue: 34/255)
    static let panel = Color(red: 16/255, green: 30/255, blue: 57/255)
    static let mist = Color(red: 190/255, green: 211/255, blue: 239/255)
    static let mint = Color(red: 128/255, green: 1, blue: 223/255)
    static let alert = Color(red: 1, green: 0.77, blue: 0.53)
    static let line = Color.white.opacity(0.1)
    static let surf = LinearGradient(
        colors: [mint, Color(red: 40/255, green: 223/255, blue: 1),
                 Color(red: 135/255, green: 147/255, blue: 1)],
        startPoint: .topLeading, endPoint: UnitPoint(x: 1, y: 0.8)
    )
}

// Preserve the geometry of the Volna mark at any display scale.
private struct WaveMark: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        for y: CGFloat in [28, 39, 50] {
            p.move(to: CGPoint(x: 8, y: y))
            p.addCurve(to: CGPoint(x: 32, y: y-14),
                       control1: CGPoint(x: 19, y: y), control2: CGPoint(x: 20, y: y-14))
            p.addCurve(to: CGPoint(x: 56, y: y),
                       control1: CGPoint(x: 44, y: y-14), control2: CGPoint(x: 45, y: y))
        }
        return p.applying(CGAffineTransform(scaleX: rect.width/64, y: rect.height/64))
    }
}

struct Dashboard: View {
    @ObservedObject var model: BenchmarkModel

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                brand
                status
                sharing
                if let error = model.error, !error.isEmpty {
                    Label {
                        Text(verbatim: error)
                    } icon: {
                        Image(systemName: "exclamationmark.triangle.fill")
                    }
                    .font(.subheadline)
                    .foregroundStyle(Palette.alert)
                    .textSelection(.enabled)
                }
                if model.rows.isEmpty {
                    instructions
                } else {
                    results
                }
            }
            .padding(.horizontal, 18)
            .padding(.top, 10)
            .padding(.bottom, 22)
            .frame(maxWidth: 650, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) { controls }
        .background(Palette.night.ignoresSafeArea())
        .foregroundStyle(.white)
        .tint(Palette.mint)
        .preferredColorScheme(.dark)
    }

    private var brand: some View {
        HStack(spacing: 7) {
            WaveMark()
                .stroke(Palette.surf, style: StrokeStyle(lineWidth: 3.1, lineCap: .round))
                .frame(width: 38, height: 38)
                .accessibilityHidden(true)
            Text("Volna AI")
                .font(.title2.bold())
                .tracking(-0.6)
            Spacer(minLength: 4)
            Label(model.simulated ? "Симулятор" : "На устройстве",
                  systemImage: model.simulated ? "desktopcomputer" : "iphone")
                .font(.caption.weight(.semibold))
                .foregroundStyle(model.simulated ? Palette.alert : Palette.mint)
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .background(.white.opacity(0.06), in: Capsule())
        }
    }

    private var status: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 6) {
                Text(verbatim: model.device)
                    .font(.title.bold())
                    .tracking(-0.6)
                if !model.backend.isEmpty {
                    Text(verbatim: model.backend)
                        .foregroundStyle(Palette.mist)
                        .font(.subheadline.weight(.medium))
                }
            }
            if model.simulated {
                Text("Скорость зависит от Mac. Для замера на iPhone запустите тест на самом телефоне.")
                    .font(.footnote)
                    .foregroundStyle(Palette.alert)
            }
            Divider().overlay(Palette.line)
            VStack(alignment: .leading, spacing: 9) {
                HStack(alignment: .firstTextBaseline) {
                    Text(verbatim: model.phase)
                        .font(.headline)
                    Spacer(minLength: 4)
                    if model.running {
                        Text(model.progress, format: .percent.precision(.fractionLength(0)))
                            .font(.subheadline.bold().monospacedDigit())
                            .foregroundStyle(Palette.mint)
                    }
                }
                if model.running {
                    ProgressView(value: min(max(model.progress, 0), 1))
                        .progressViewStyle(.linear)
                }
                if !model.detail.isEmpty {
                    Text(verbatim: model.detail)
                        .font(.subheadline)
                        .foregroundStyle(Palette.mist)
                }
            }
            if !model.thermal.isEmpty {
                Label {
                    Text(verbatim: "Нагрев · " + model.thermal)
                } icon: {
                    Image(systemName: "thermometer.medium")
                }
                .foregroundStyle(Palette.mist)
                .font(.footnote.weight(.medium))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .background {
            ZStack(alignment: .topTrailing) {
                LinearGradient(colors: [Color(red: 0.09, green: 0.2, blue: 0.34), Palette.panel],
                               startPoint: .topLeading, endPoint: .bottomTrailing)
                WaveMark()
                    .stroke(Palette.surf, lineWidth: 7)
                    .frame(width: 224, height: 224)
                    .offset(x: 68, y: -66)
                    .opacity(0.09)
            }
            .clipShape(RoundedRectangle(cornerRadius: 22))
            .accessibilityHidden(true)
        }
        .overlay(RoundedRectangle(cornerRadius: 22).strokeBorder(Palette.line))
    }

    private var sharing: some View {
        VStack(alignment: .leading, spacing: 7) {
            if model.forcedLocal {
                Label("Этот тест сохраняется только на устройстве.", systemImage:"lock")
            } else {
                Toggle("Только локально", isOn:$model.localOnly)
                    .disabled(model.running || model.sending)
                    .font(.subheadline.bold())
                    .foregroundStyle(.white)
                if model.localOnly {
                    Text("Сводки остаются на устройстве.")
                } else {
                    Text("После теста на volna.patternvo.id автоматически уйдут модель устройства, версия iOS, скорость, нагрев и результаты проверок. Тексты, имя устройства и серийный номер не отправляются.")
                    if !model.delivery.isEmpty {
                        Text(verbatim:model.delivery).foregroundStyle(model.pending.isEmpty ? Palette.mint : Palette.alert)
                    }
                    if !model.sending && !model.pending.isEmpty {
                        Button("Повторить отправку · в очереди \(model.pending.count)") { model.retry() }
                            .font(.subheadline.bold()).disabled(model.running)
                        Text("Режим «Только локально» очистит очередь.")
                    }
                }
            }
        }
        .font(.footnote)
        .foregroundStyle(Palette.mist)
        .padding(.horizontal, 3)
    }

    private var instructions: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Что измеряем").font(.title3.bold())
            guidance("text.alignleft", "Текст", "Генерацию на русском и английском с Flow.")
            guidance("chevron.left.forwardslash.chevron.right", "Вызовы функций",
                     "Модель готовит 5 запросов о прибытии машин и 4 о наличии товара. Запросы никуда не отправляются.")
            guidance("checkmark.seal", "Совпадение ответов",
                     "Показываем ускорение только при совпадении токенов с Original.")
        }
        .padding(.horizontal, 3)
    }

    private func guidance(_ icon: String, _ title: String, _ note: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: icon)
                .font(.body.weight(.semibold))
                .foregroundStyle(Palette.mint)
                .frame(width: 36, height: 36)
                .background(Palette.mint.opacity(0.08), in: RoundedRectangle(cornerRadius: 11))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: title).font(.subheadline.bold())
                Text(verbatim: note).font(.footnote).foregroundStyle(Palette.mist)
            }
        }
        .accessibilityElement(children: .combine)
    }

    private var results: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Скорость генерации").font(.title3.bold())
            Text("Токены в секунду после первого токена. Каждая пара имеет свою шкалу.")
                .font(.footnote)
                .foregroundStyle(Palette.mist)
            ForEach(model.rows) { row in
                Comparison(row: row)
            }
            Text("Совпадение с Original показывает, что оба режима сгенерировали один и тот же ответ. Его правильность нужно проверять отдельно.")
                .font(.footnote)
                .foregroundStyle(Palette.mist)
                .padding(.top, 3)
        }
    }

    private var controls: some View {
        VStack(spacing: 0) {
            Divider().overlay(Palette.line)
            HStack(spacing: 12) {
                Button {
                    if model.running { model.stop() } else { model.start() }
                } label: {
                    Label(model.stopping ? "Остановка…" : model.running ? "Остановить" :
                            model.rows.isEmpty ? "Запустить тест" : "Повторить тест",
                          systemImage: model.running ? "stop.fill" : "play.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity, minHeight: 54)
                        .foregroundStyle(Palette.night)
                        .background(model.running ? Palette.alert : Palette.mint,
                                    in: RoundedRectangle(cornerRadius: 16))
                }
                .accessibilityIdentifier("volna.run")
                .disabled(model.sending || model.stopping || (!model.running && !model.ready))
                .opacity(model.sending || model.stopping || (!model.running && !model.ready) ? 0.55 : 1)
                if let url = model.reportURL, !model.running {
                    ShareLink(item: url) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.title3.weight(.semibold))
                            .frame(width: 54, height: 54)
                            .background(Palette.panel, in: RoundedRectangle(cornerRadius: 16))
                    }
                    .accessibilityLabel("Поделиться отчётом JSON")
                }
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .frame(maxWidth: 650)
        }
        .background(Palette.night)
    }
}

private struct Comparison: View {
    let row: BenchRow

    private var scale: Double { max(row.original, row.accelerated) }

    private func number(_ value: Double, digits: Int = 1) -> String {
        guard value.isFinite, value >= 0 else { return "—" }
        return value.formatted(.number.locale(Locale(identifier: "ru_RU"))
            .precision(.fractionLength(digits)))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(verbatim: row.label).font(.headline).fixedSize(horizontal:false,vertical:true)
                Text(verbatim: row.lang)
                    .font(.caption2.bold().monospaced())
                    .foregroundStyle(Palette.mist)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 5))
                Spacer(minLength: 2)
                if let gain = row.speedup, gain.isFinite {
                    Text(verbatim: number(gain, digits: 2) + "×")
                        .font(.title3.bold().monospacedDigit())
                        .foregroundStyle(row.accelerated >= row.original ? Palette.mint : Palette.alert)
                }
            }
            if row.mode == "Wide80" {
                Text(row.id.contains("stock")
                    ? "4 вызова check_stock · товар, склад и партия"
                    : "5 вызовов truck_eta · машина и склад")
                    .font(.footnote).foregroundStyle(Palette.mist)
            }
            rate("Original", row.original, Palette.mist)
            rate(row.mode, row.accelerated, Palette.mint)
            if let position = row.firstDifference {
                Text("Первое расхождение на токене \(position)").foregroundStyle(Palette.alert).font(.footnote)
            }
            if let valid = row.optimized.valid {
                let ok = valid && row.baseline.valid == true
                Text(ok ? "Функции и аргументы верны" : "Ошибка в вызовах функций")
                    .foregroundStyle(ok ? Palette.mint : Palette.alert).font(.footnote)
            }
            Divider().overlay(Palette.line)
            DisclosureGroup {
                VStack(spacing: 6) {
                    LabeledContent("Токенов") { Text(verbatim: String(row.count)) }
                    LabeledContent("Время Original") { Text(verbatim: number(row.baselineMS) + " мс") }
                    LabeledContent {
                        Text(verbatim: number(row.acceleratedMS) + " мс")
                    } label: {
                        Text(verbatim: "Время " + row.mode)
                    }
                }
                .font(.footnote.monospacedDigit())
                .foregroundStyle(Palette.mist)
                .padding(.top, 8)
            } label: {
                Label(row.exact ? "Токены совпали" : "Ответы различаются",
                      systemImage: row.exact ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(row.exact ? Palette.mint : Palette.alert)
            }
        }
        .padding(16)
        .background(Palette.panel, in: RoundedRectangle(cornerRadius: 18))
        .overlay(RoundedRectangle(cornerRadius: 18).strokeBorder(Palette.line))
    }

    private func rate(_ name: String, _ value: Double, _ color: Color) -> some View {
        let fraction = scale > 0 && scale.isFinite && value.isFinite ? max(0, value/scale) : 0
        return HStack(spacing: 8) {
            Text(verbatim: name).font(.subheadline).frame(minWidth: 64, alignment: .leading)
            GeometryReader { geo in
                Capsule().fill(Palette.line).overlay(alignment: .leading) {
                    Capsule().fill(color).frame(width: geo.size.width * fraction)
                }
            }
            .frame(height: 8)
            .accessibilityHidden(true)
            Text(verbatim: number(value)).font(.subheadline.bold().monospacedDigit())
                .frame(minWidth: 60, alignment: .trailing)
        }
        .foregroundStyle(color)
        .accessibilityElement(children: .combine)
    }
}
